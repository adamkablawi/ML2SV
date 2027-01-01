// Text generator with a serial terminal interface.
//
// Type a prompt and press Enter to generate GEN_CHARS characters. Typing anything
// stops early. Enter on an empty line continues the last text. Characters outside
// the model's vocabulary are ignored.
module tinylm_uart
    import tinylm_params::*;
#(
    parameter int CLKS_PER_BIT = 434,       // 50 MHz / 115200 baud
    parameter int GEN_CHARS = 500,
    parameter MEM_DIR = "rtl/mem"
) (
    input  logic       clk,
    input  logic       rst,
    input  logic       rxd,
    output logic       txd,
    input  logic [3:0] temperature,         // in eighths, read when Enter is pressed
    output logic       busy,
    output logic [6:0] last_char
);
    localparam logic [7:0] CR = 8'h0D, LF = 8'h0A, BS = 8'h08, DEL = 8'h7F;

    typedef enum logic [3:0] {GREET, PROMPT, LOOKUP, FEED, WAIT, SETTLE, PUSH, EMIT} state_t;
    state_t state;

    // ---------------------------------------------------------------- serial port
    logic        rx_valid, rx_waiting, tx_ready;
    logic [7:0]  rx_data, rx_byte;
    logic [31:0] tx_bytes;                  // sent lowest byte first
    logic [2:0]  tx_left;
    logic        tx_idle;

    uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_rx (.clk, .rst, .rxd, .valid(rx_valid), .data(rx_data));
    uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_tx (.clk, .rst, .valid(!tx_idle), .ready(tx_ready),
                                                 .data(tx_bytes[7:0]), .txd);
    assign tx_idle = (tx_left == '0);

    // typed characters wait here while an echo is being sent
    logic [7:0] rx_queue [0:15];
    logic [3:0] rx_head, rx_tail;
    logic       rx_pop;
    always_ff @(posedge clk) begin
        if (rx_valid) rx_queue[rx_tail] <= rx_data;
        if (rst) begin
            rx_head <= '0;
            rx_tail <= '0;
        end else begin
            if (rx_valid) rx_tail <= rx_tail + 1'b1;
            if (rx_pop) rx_head <= rx_head + 1'b1;
        end
    end
    assign rx_waiting = (rx_head != rx_tail);
    assign rx_byte = rx_queue[rx_head];

    // ---------------------------------------------------------------- text window
    // The last tokens, in a circular buffer. "sent" counts those the core has seen.
    logic [6:0] history [0:CTX-1];
    logic [5:0] first;
    logic [6:0] count, sent;
    logic       push;
    logic [6:0] push_token;
    logic       fresh;                      // the next typed character starts a new prompt

    // ---------------------------------------------------------------- model
    logic               core_ready, core_done, feed, sampling, start;
    logic               logit_valid;
    logic [6:0]         logit_index, picked;
    logic signed [31:0] logit_value;
    logic [7:0]         typed_token, picked_char;
    logic [31:0]        clock_count;        // seeds the sampler from typing times
    logic [3:0]         temperature_q;

    assign feed     = (state == FEED) && core_ready;
    assign sampling = (sent + 7'd1 == count);
    assign start    = (state == PROMPT) && rx_waiting && tx_idle && (rx_byte == CR || rx_byte == LF);
    // an ordinary character stays in the queue until its table lookup is done
    assign rx_pop   = rx_waiting && (busy || start || state == LOOKUP ||
                                  (state == PROMPT && tx_idle && (rx_byte == BS || rx_byte == DEL)));

    /* verilator lint_off PINCONNECTEMPTY */
    tinylm #(.MEM_DIR(MEM_DIR)) u_core (
        .clk, .rst, .in_valid(feed), .in_ready(core_ready), .in_first(sent == '0),
        .in_token(history[first + sent[5:0]]), .error(), .logit_valid, .logit_index, .logit_value,
        .done(core_done), .best_token());
    /* verilator lint_on PINCONNECTEMPTY */
    sampler #(.MEM_DIR(MEM_DIR)) u_sampler (
        .clk, .rst, .seed_valid(start), .seed(clock_count), .temperature(temperature_q),
        .logit_valid(logit_valid && sampling), .logit_index, .logit_value, .token(picked));
    rom #(.WIDTH(8), .DEPTH(128), .FILE({MEM_DIR, "/ascii_to_token.mem"}))
        u_encode (.clk, .addr(rx_byte[6:0]), .data(typed_token));
    rom #(.WIDTH(8), .DEPTH(VOCAB), .FILE({MEM_DIR, "/token_to_ascii.mem"}))
        u_decode (.clk, .addr(picked), .data(picked_char));

    // ---------------------------------------------------------------- control
    logic [2:0]                   settle;
    localparam int REM_W = $clog2(GEN_CHARS + 1);
    logic [REM_W-1:0] remaining;
    logic             stop, typed_ok;

    assign typed_ok   = !rx_byte[7] && !typed_token[7];
    assign busy       = (state inside {FEED, WAIT, SETTLE, PUSH, EMIT});
    assign push       = (state == PUSH) || (state == LOOKUP && typed_ok) || (start && count == '0);
    assign push_token = (state == PUSH) ? picked : (state == LOOKUP) ? typed_token[6:0] : NEWLINE_TOKEN;

    // a new prompt replaces the old text
    logic [6:0] old_count;
    assign old_count = (state == LOOKUP && fresh) ? '0 : count;
    always_ff @(posedge clk) if (push) history[first + old_count[5:0]] <= push_token;

    always_ff @(posedge clk) begin
        clock_count <= clock_count + 1'b1;
        if (!tx_idle && tx_ready) begin
            tx_bytes <= tx_bytes >> 8;
            tx_left  <= tx_left - 1'b1;
        end
        if (push) begin
            if (old_count == 7'(CTX)) begin     // full: drop the oldest token and start over
                first <= first + 1'b1;
                sent  <= '0;
            end else count <= old_count + 1'b1;
        end
        if (busy && rx_waiting && rx_byte != CR && rx_byte != LF) stop <= 1'b1;

        case (state)
            GREET: if (tx_idle) begin
                tx_bytes <= {8'h20, 8'h3E, LF, CR};         // newline, then "> "
                tx_left  <= 3'd4;
                state    <= PROMPT;
            end
            PROMPT: if (rx_waiting && tx_idle) begin
                if (start) begin
                    temperature_q <= temperature;
                    remaining     <= REM_W'(GEN_CHARS);
                    sent          <= '0;
                    stop          <= 1'b0;
                    state         <= FEED;
                end else if (rx_byte == BS || rx_byte == DEL) begin
                    if (count != '0 && !fresh) begin
                        count    <= count - 1'b1;
                        tx_bytes <= {8'h00, BS, 8'h20, BS};
                        tx_left  <= 3'd3;
                    end
                end else state <= LOOKUP;
            end
            LOOKUP: begin
                if (typed_ok) begin
                    tx_bytes <= {24'd0, rx_byte};           // echo
                    tx_left  <= 3'd1;
                    fresh    <= 1'b0;
                end
                state <= PROMPT;
            end
            FEED: if (core_ready) state <= WAIT;
            WAIT: if (core_done) begin
                settle <= '0;
                if (sampling) state <= SETTLE;
                else begin
                    sent  <= sent + 1'b1;
                    state <= FEED;
                end
            end
            SETTLE: begin                                   // sampler, then character lookup
                settle <= settle + 1'b1;
                if (settle == 3'd5) begin
                    sent  <= sent + 1'b1;
                    state <= PUSH;
                end
            end
            PUSH: state <= EMIT;
            EMIT: if (tx_idle) begin
                last_char <= picked_char[6:0];
                tx_bytes  <= (picked_char == LF) ? {16'd0, LF, CR} : {24'd0, picked_char};
                tx_left   <= (picked_char == LF) ? 3'd2 : 3'd1;
                remaining <= remaining - 1'b1;
                fresh     <= 1'b1;
                if (stop || remaining == 1) state <= GREET;
                else state <= FEED;
            end
            default: state <= GREET;
        endcase

        if (rst) begin
            state       <= GREET;
            clock_count <= '0;
            tx_left     <= '0;
            first       <= '0;
            count       <= '0;
            sent        <= '0;
            stop        <= 1'b0;
            fresh       <= 1'b0;
            last_char   <= '0;
        end
    end
endmodule
