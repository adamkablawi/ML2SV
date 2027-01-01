// Softmax over one head's scores, then the weighted average of its values.
module softmax_mix
    import tinylm_params::*;
    import tinylm_pkg::*;
#(
    parameter MEM_DIR = "rtl/mem"
) (
    input  logic               clk,
    input  logic               rst,
    // scores arrive first, in order from index 0
    input  logic               score_we,
    input  logic [5:0]         score_index,
    input  logic signed [19:0] score_value,
    input  logic               start,
    input  logic [5:0]         last,        // index of the newest position
    input  logic [23:0]        rq_score,
    input  logic [23:0]        rq_avg,
    output logic [5:0]         v_index,     // v_data arrives one cycle later
    input  logic [LANES*8-1:0] v_data,
    output logic               div_start,   // computes 2**31 / div_den
    output logic [22:0]        div_den,
    input  logic               div_done,
    input  logic [16:0]        div_quot,
    output logic               out_valid,
    output logic [3:0]         out_index,
    output logic signed [7:0]  out_value,
    output logic               done
);
    typedef enum logic [2:0] {IDLE, MIX, MIX_WAIT, DIVIDE, AVERAGE, AVERAGE_WAIT} state_t;
    state_t state;

    logic signed [19:0] scores [0:CTX-1];
    logic signed [19:0] max;
    always_ff @(posedge clk)
        if (score_we) begin
            scores[score_index] <= score_value;
            if (score_index == '0 || score_value > max) max <= score_value;
        end

    // mix pipeline: 1 score, 2 distance from max, 3 multiply, 4 table, 5 products, then sum
    logic [5:0]         index;
    logic [5:0]         index_q [1:3];
    logic [5:1]         valid;
    logic signed [19:0] score1;
    logic [20:0]        diff2;
    logic [63:0]        scaled3, table_index;
    logic               over4;
    logic [15:0]        exp_data, weight4, weight5;
    logic signed [24:0] prod5 [0:LANES-1];
    logic signed [31:0] acc [0:LANES-1];
    logic [22:0]        total;

    assign v_index     = index_q[3];
    assign table_index = round_shift($signed(scaled3), rq_score[5:0]);
    assign weight4     = over4 ? '0 : exp_data;
    assign div_den     = total;
    rom #(.WIDTH(16), .DEPTH(EXP_SIZE), .FILE({MEM_DIR, "/exp.mem"}))
        u_exp (.clk, .addr(table_index[8:0]), .data(exp_data));

    // average pipeline: 1 divide by total, 2 multiply, 3 shift
    logic [3:0]         lane;
    logic [3:0]         lane_q [1:2];
    logic [2:1]         avg_valid;
    logic signed [49:0] avg1;
    logic signed [63:0] avg2;

    always_ff @(posedge clk) begin
        div_start  <= 1'b0;
        valid      <= {valid[4:1], state == MIX};
        index_q[1] <= index;
        index_q[2] <= index_q[1];
        index_q[3] <= index_q[2];
        score1     <= scores[index];
        diff2      <= 21'(max) - 21'(score1);
        scaled3    <= 64'(diff2) * 64'(rq_score[23:8]);
        over4      <= table_index >= 64'(EXP_SIZE);
        weight5    <= weight4;
        for (int i = 0; i < LANES; i++)
            prod5[i] <= 25'($signed({1'b0, weight4})) * 25'($signed(v_data[8*i +: 8]));
        if (state == IDLE) begin
            total <= '0;
            for (int i = 0; i < LANES; i++) acc[i] <= '0;
        end else if (valid[5]) begin
            total <= total + 23'(weight5);
            for (int i = 0; i < LANES; i++) acc[i] <= acc[i] + 32'(prod5[i]);
        end

        avg_valid <= {avg_valid[1], state == AVERAGE};
        lane_q[1] <= lane;
        lane_q[2] <= lane_q[1];
        avg1      <= 50'(acc[lane]) * 50'($signed({1'b0, div_quot}));
        avg2      <= round_shift(64'(avg1), 6'd16) * $signed({48'd0, rq_avg[23:8]});
        out_valid <= avg_valid[2];
        out_index <= lane_q[2];
        out_value <= 8'(clamp(round_shift(avg2, rq_avg[5:0]), 64'sd127));
        done      <= out_valid && out_index == 4'(LANES - 1);

        case (state)
            IDLE: if (start) begin state <= MIX; index <= '0; end
            MIX: begin
                index <= index + 1'b1;
                if (index == last) state <= MIX_WAIT;
            end
            MIX_WAIT: if (valid == '0) begin state <= DIVIDE; div_start <= 1'b1; end
            DIVIDE: if (div_done) begin state <= AVERAGE; lane <= '0; end
            AVERAGE: begin
                lane <= lane + 1'b1;
                if (lane == 4'(LANES - 1)) state <= AVERAGE_WAIT;
            end
            AVERAGE_WAIT: if (done) state <= IDLE;
            default: state <= IDLE;
        endcase
        if (rst) begin
            state     <= IDLE;
            div_start <= 1'b0;
            valid     <= '0;
            avg_valid <= '0;
            out_valid <= 1'b0;
            done      <= 1'b0;
        end
    end
endmodule
