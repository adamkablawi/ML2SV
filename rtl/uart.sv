// 8 data bits, no parity, 1 stop bit.
module uart_rx #(
    parameter int CLKS_PER_BIT = 434
) (
    input  logic       clk,
    input  logic       rst,
    input  logic       rxd,
    output logic       valid,           // one-cycle pulse
    output logic [7:0] data
);
    localparam int W = $clog2(CLKS_PER_BIT);
    logic [1:0]   sync;
    logic         busy;
    logic [W-1:0] timer;
    logic [3:0]   bits;                 // 0 start, 1-8 data, 9 stop

    always_ff @(posedge clk) begin
        sync  <= {sync[0], rxd};
        valid <= 1'b0;
        if (rst) begin
            sync <= 2'b11;
            busy <= 1'b0;
        end else if (!busy) begin
            if (!sync[1]) begin
                busy  <= 1'b1;
                bits  <= '0;
                timer <= W'(CLKS_PER_BIT / 2 - 1);      // sample mid-bit
            end
        end else if (timer != '0) timer <= timer - 1'b1;
        else begin
            timer <= W'(CLKS_PER_BIT - 1);
            bits  <= bits + 1'b1;
            if (bits == 4'd0) busy <= !sync[1];         // ignore glitches
            else if (bits == 4'd9) begin
                busy  <= 1'b0;
                valid <= sync[1];
            end else data <= {sync[1], data[7:1]};
        end
    end
endmodule

module uart_tx #(
    parameter int CLKS_PER_BIT = 434
) (
    input  logic       clk,
    input  logic       rst,
    input  logic       valid,
    output logic       ready,
    input  logic [7:0] data,
    output logic       txd
);
    localparam int W = $clog2(CLKS_PER_BIT);
    logic [8:0]   shift;
    logic [W-1:0] timer;
    logic [3:0]   bits;                 // bits left to finish

    assign ready = (bits == '0);
    always_ff @(posedge clk) begin
        if (rst) begin
            txd  <= 1'b1;
            bits <= '0;
        end else if (ready) begin
            if (valid) begin
                txd   <= 1'b0;
                shift <= {1'b1, data};
                bits  <= 4'd10;
                timer <= W'(CLKS_PER_BIT - 1);
            end
        end else if (timer != '0) timer <= timer - 1'b1;
        else begin
            timer <= W'(CLKS_PER_BIT - 1);
            bits  <= bits - 1'b1;
            txd   <= shift[0];
            shift <= {1'b1, shift[8:1]};
        end
    end
endmodule
