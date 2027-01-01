// Picks the next token at random, in proportion to softmax(logits / temperature).
//
// Adding Gumbel noise to each logit and taking the largest does exactly this, with
// no exponentials or division. Noise is scaled by the temperature instead of
// dividing the logits by it. Temperature 0 picks the most likely token.
module sampler
    import tinylm_params::*;
#(
    parameter MEM_DIR = "rtl/mem"
) (
    input  logic               clk,
    input  logic               rst,
    input  logic               seed_valid,
    input  logic [31:0]        seed,        // mixed into the random state
    input  logic [3:0]         temperature, // in eighths
    input  logic               logit_valid, // at least 2 cycles apart
    input  logic [6:0]         logit_index,
    input  logic signed [31:0] logit_value,
    output logic [6:0]         token        // valid 3 cycles after the last logit
);
    logic [31:0] state, mixed, s1, s2;
    logic signed [15:0] noise;

    // xorshift32, which must never reach zero
    assign mixed = state ^ seed;
    assign s1    = state ^ (state << 13);
    assign s2    = s1 ^ (s1 >> 17);
    always_ff @(posedge clk) begin
        if (rst) state <= 32'h1;
        else if (seed_valid) state <= (mixed == '0) ? 32'h1 : mixed;
        else if (logit_valid) state <= s2 ^ (s2 << 5);
    end
    rom #(.WIDTH(16), .DEPTH(NOISE_SIZE), .FILE({MEM_DIR, "/gumbel.mem"}))
        u_noise (.clk, .addr(state[31:21]), .data(noise));

    // score = 8 * logit + 8 * temperature * noise, with 16 fraction bits
    logic signed [20:0] scaled1;
    logic signed [35:0] logit1, score2, best;
    logic [6:0]         index1, index2;
    logic               valid1, valid2;
    always_ff @(posedge clk) begin
        valid1  <= logit_valid && !rst;
        valid2  <= valid1 && !rst;
        index1  <= logit_index;
        index2  <= index1;
        logit1  <= 36'(logit_value) <<< 3;
        scaled1 <= 21'(noise) * 21'($signed({1'b0, temperature}));
        score2  <= logit1 + (36'(scaled1) <<< 5);
        if (valid2 && (index2 == '0 || score2 > best)) begin
            best  <= score2;
            token <= index2;
        end
    end
endmodule
