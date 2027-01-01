// TinyLM inference core, bit-exact with c/tinylm_int8.c.
//
// Send one token at a time, with in_first set on the first one of a sequence.
// Each token produces VOCAB logits (16 fraction bits), then a done pulse with the
// most likely next token. Keys and values of earlier tokens are cached, so only
// the new token is computed. A sequence holds up to CTX tokens: to slide the
// window, start a new sequence and resend the tokens to keep. A token that is out
// of range or does not fit is dropped with an error pulse.
module tinylm
    import tinylm_params::*;
    import tinylm_pkg::*;
#(
    parameter MEM_DIR = "rtl/mem"
) (
    input  logic               clk,
    input  logic               rst,         // synchronous, active high
    input  logic               in_valid,
    output logic               in_ready,
    input  logic               in_first,
    input  logic [6:0]         in_token,
    output logic               error,
    output logic               logit_valid,
    output logic [6:0]         logit_index,
    output logic signed [31:0] logit_value,
    output logic               done,
    output logic [6:0]         best_token   // valid with done
);
    typedef enum logic [3:0] {
        IDLE, EMBED_TOK, EMBED_POS,
        NORM_ATT, MAT_Q, MAT_K, MAT_V, SCORE, MIX, MAT_O,
        NORM_FFN, MAT_UP, MAT_DOWN,
        NORM_OUT, LOGITS
    } state_t;
    state_t state;
    logic       go;                         // first cycle of each step
    logic       layer;
    logic [1:0] head;
    logic [6:0] token;
    logic [6:0] length;                     // tokens in the sequence, including this one
    logic [5:0] pos;                        // position of this token
    logic       eng_done, norm_done, mix_done;

    // ---------------------------------------------------------------- sequencer
    logic accept, fits;
    assign in_ready = (state == IDLE);
    assign accept   = in_valid && in_ready;
    assign fits     = in_token < 7'(VOCAB) && (in_first || length < 7'(CTX));

    always_ff @(posedge clk) begin
        go    <= 1'b0;
        done  <= 1'b0;
        error <= 1'b0;
        if (rst) begin
            state  <= IDLE;
            length <= '0;
        end else if (state == IDLE) begin
            if (accept && !fits) error <= 1'b1;
            else if (accept) begin
                token  <= in_token;
                pos    <= in_first ? '0 : length[5:0];
                length <= in_first ? 7'd1 : length + 1'b1;
                layer  <= 1'b0;
                head   <= '0;
                go     <= 1'b1;
                state  <= EMBED_TOK;
            end
        end else if (eng_done || norm_done || mix_done) begin
            go <= 1'b1;
            case (state)
                EMBED_TOK: state <= EMBED_POS;
                EMBED_POS: state <= NORM_ATT;
                NORM_ATT:  state <= MAT_Q;
                MAT_Q:     state <= MAT_K;
                MAT_K:     state <= MAT_V;
                MAT_V:     state <= SCORE;
                SCORE:     state <= MIX;
                MIX: begin
                    head  <= head + 1'b1;
                    if (head == 2'(N_HEADS - 1)) state <= MAT_O;
                    else state <= SCORE;
                end
                MAT_O:     state <= NORM_FFN;
                NORM_FFN:  state <= MAT_UP;
                MAT_UP:    state <= MAT_DOWN;
                MAT_DOWN: begin
                    layer <= 1'b1;
                    if (layer == 1'(N_LAYERS - 1)) state <= NORM_OUT;
                    else state <= NORM_ATT;
                end
                NORM_OUT:  state <= LOGITS;
                default: begin              // LOGITS
                    go    <= 1'b0;
                    done  <= 1'b1;
                    state <= IDLE;
                end
            endcase
        end
    end

    // ---------------------------------------------------------------- storage
    logic signed [15:0] x [0:D-1];          // residual stream
    logic [LANES*8-1:0] h [0:3];            // normalized vector, then attention output
    logic [LANES*8-1:0] q [0:3];            // query, one word per head
    logic [LANES*8-1:0] up [0:15];          // feed-forward hidden layer (unsigned)
    logic [LANES*8-1:0] k_data, v_data, rom_data;

    // ---------------------------------------------------------------- matrix engine
    logic               eng_start, eng_elementwise, eng_hold, eng_valid;
    logic [12:0]        w_base, w_addr;
    logic [3:0]         last_word, word;
    logic [7:0]         last_row, row, out_row;
    logic [10:0]        s_base, s_addr;
    logic [23:0]        s_data;
    logic [LANES*9-1:0] src;
    logic signed [47:0] eng_value;

    always_comb begin
        eng_start       = go;
        eng_elementwise = 1'b0;
        eng_hold        = 1'b0;
        w_base          = W_TOK;
        s_base          = S_LOGIT;
        last_word       = 4'(D / LANES - 1);
        last_row        = 8'(D - 1);
        case (state)
            EMBED_TOK: begin
                eng_elementwise = 1'b1;
                eng_hold        = 1'b1;
                last_word       = '0;
                w_base          = W_TOK + {4'd0, token, 2'd0};
                s_base          = S_TOK + 11'(token);
            end
            EMBED_POS: begin
                eng_elementwise = 1'b1;
                eng_hold        = 1'b1;
                last_word       = '0;
                w_base          = W_POS + {5'd0, pos, 2'd0};
                s_base          = S_POS + 11'(pos);
            end
            MAT_Q: begin w_base = W_WQ[13*layer +: 13]; s_base = S_WQ[11*layer +: 11]; end
            MAT_K: begin w_base = W_WK[13*layer +: 13]; s_base = S_WK[11*layer +: 11]; end
            MAT_V: begin w_base = W_WV[13*layer +: 13]; s_base = S_WV[11*layer +: 11]; end
            MAT_O: begin w_base = W_WO[13*layer +: 13]; s_base = S_WO[11*layer +: 11]; end
            SCORE: begin                    // one row per cached key
                last_word = '0;
                last_row  = 8'(pos);
            end
            MAT_UP: begin
                w_base   = W_UP[13*layer +: 13];
                s_base   = S_UP[11*layer +: 11];
                last_row = 8'(D_FF - 1);
            end
            MAT_DOWN: begin
                w_base    = W_DOWN[13*layer +: 13];
                s_base    = S_DOWN[11*layer +: 11];
                last_word = 4'(D_FF / LANES - 1);
            end
            LOGITS: last_row = 8'(VOCAB - 1);
            default: eng_start = 1'b0;
        endcase
    end

    // lanes are 9 bits so they hold both int8 and the unsigned hidden layer
    logic [LANES*8-1:0] src_word;
    always_comb begin
        case (state)
            SCORE:    src_word = q[head];
            MAT_DOWN: src_word = up[word];
            default:  src_word = h[word[1:0]];
        endcase
        for (int i = 0; i < LANES; i++)
            src[9*i +: 9] = {(state != MAT_DOWN) & src_word[8*i + 7], src_word[8*i +: 8]};
    end

    mac_engine u_engine (
        .clk, .rst, .start(eng_start), .w_base, .last_word, .last_row,
        .elementwise(eng_elementwise), .raw(state == SCORE), .s_base, .s_hold(eng_hold),
        .row, .word, .w_addr, .src, .w_data(state == SCORE ? k_data : rom_data),
        .s_addr, .s_data, .out_valid(eng_valid), .out_row, .out_value(eng_value), .done(eng_done));
    rom #(.WIDTH(LANES*8), .DEPTH(WEIGHT_WORDS), .FILE({MEM_DIR, "/weights.mem"}))
        u_weights (.clk, .addr(w_addr), .data(rom_data));
    rom #(.WIDTH(24), .DEPTH(SCALE_WORDS), .FILE({MEM_DIR, "/scales.mem"}))
        u_scales (.clk, .addr(s_addr), .data(s_data));

    // ---------------------------------------------------------------- RMSNorm
    logic               norm_start, norm_valid;
    logic [8:0]         g_base, g_addr;
    logic [5:0]         g_shift, x_addr, norm_index;
    logic signed [15:0] g_data;
    logic signed [7:0]  norm_value;
    logic               norm_div_start, mix_div_start, div_done;
    logic [22:0]        norm_div_den, mix_div_den;
    logic [46:0]        div_quot;

    always_comb begin
        norm_start = go && (state == NORM_ATT || state == NORM_FFN || state == NORM_OUT);
        case (state)
            NORM_ATT: begin g_base = G_NORM1[9*layer +: 9]; g_shift = NORM1_SHIFT[6*layer +: 6]; end
            NORM_FFN: begin g_base = G_NORM2[9*layer +: 9]; g_shift = NORM2_SHIFT[6*layer +: 6]; end
            default:  begin g_base = G_NORM_F;       g_shift = NORM_F_SHIFT;       end
        endcase
    end
    norm_unit u_norm (
        .clk, .rst, .start(norm_start), .g_base, .shift(g_shift),
        .x_addr, .x_data(x[x_addr]), .g_addr, .g_data,
        .div_start(norm_div_start), .div_den(norm_div_den), .div_done, .div_quot(div_quot[40:0]),
        .out_valid(norm_valid), .out_index(norm_index), .out_value(norm_value), .done(norm_done));
    rom #(.WIDTH(16), .DEPTH(GAIN_WORDS), .FILE({MEM_DIR, "/gains.mem"}))
        u_gains (.clk, .addr(g_addr), .data(g_data));

    // the two units never run at the same time, so they share one divider
    divider #(.N(47), .M(23)) u_divider (
        .clk, .rst, .start(norm_div_start | mix_div_start),
        .num(norm_div_start ? 47'd1 << 46 : 47'd1 << 31),
        .den(norm_div_start ? norm_div_den : mix_div_den),
        .done(div_done), .quot(div_quot));

    // ---------------------------------------------------------------- attention
    logic               mix_valid;
    logic [3:0]         mix_index;
    logic [5:0]         v_index;
    logic signed [7:0]  mix_value;
    logic signed [7:0]  eng_int8;

    assign eng_int8 = 8'(clamp(64'(eng_value), 64'sd127));
    cache_ram #(.LANES(LANES), .DEPTH(N_LAYERS*CTX*N_HEADS)) u_keys (
        .clk, .we(eng_valid && state == MAT_K), .waddr({layer, pos, out_row[5:4]}),
        .wlane(out_row[3:0]), .wdata(eng_int8), .raddr({layer, row[5:0], head}), .rdata(k_data));
    cache_ram #(.LANES(LANES), .DEPTH(N_LAYERS*CTX*N_HEADS)) u_values (
        .clk, .we(eng_valid && state == MAT_V), .waddr({layer, pos, out_row[5:4]}),
        .wlane(out_row[3:0]), .wdata(eng_int8), .raddr({layer, v_index, head}), .rdata(v_data));
    softmax_mix #(.MEM_DIR(MEM_DIR)) u_mix (
        .clk, .rst, .score_we(eng_valid && state == SCORE), .score_index(out_row[5:0]),
        .score_value(eng_value[19:0]), .start(go && state == MIX), .last(pos),
        .rq_score(RQ_SCORE[24*layer +: 24]), .rq_avg(RQ_AVG[24*layer +: 24]), .v_index, .v_data,
        .div_start(mix_div_start), .div_den(mix_div_den), .div_done, .div_quot(div_quot[16:0]),
        .out_valid(mix_valid), .out_index(mix_index), .out_value(mix_value), .done(mix_done));

    // ---------------------------------------------------------------- results
    logic signed [15:0] x_old;
    assign x_old = (state == EMBED_TOK) ? '0 : x[out_row[5:0]];

    always_ff @(posedge clk) begin
        if (eng_valid)
            case (state)
                EMBED_TOK, EMBED_POS, MAT_O, MAT_DOWN:
                    x[out_row[5:0]] <= 16'(clamp(64'(x_old) + 64'(eng_value), 64'sd32767));
                MAT_Q: q[out_row[5:4]][8*out_row[3:0] +: 8] <= eng_int8;
                MAT_UP:                     // ReLU
                    up[out_row[7:4]][8*out_row[3:0] +: 8] <=
                        eng_value < 0 ? 8'd0 : eng_value > 48'sd255 ? 8'd255 : eng_value[7:0];
                default: ;
            endcase
        if (norm_valid) h[norm_index[5:4]][8*norm_index[3:0] +: 8] <= norm_value;
        if (mix_valid)  h[head][8*mix_index +: 8] <= mix_value;
    end

    logic signed [31:0] best_value;
    assign logit_valid = eng_valid && state == LOGITS;
    assign logit_index = out_row[6:0];
    assign logit_value = eng_value[31:0];
    always_ff @(posedge clk)
        if (logit_valid && (logit_index == '0 || logit_value > best_value)) begin
            best_value <= logit_value;
            best_token <= logit_index;
        end
endmodule
