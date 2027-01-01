// RMSNorm of the residual stream: int16 in, int8 out.
module norm_unit
    import tinylm_params::*;
    import tinylm_pkg::*;
(
    input  logic               clk,
    input  logic               rst,
    input  logic               start,
    input  logic [8:0]         g_base,
    input  logic [5:0]         shift,
    output logic [5:0]         x_addr,      // x_data is combinational
    input  logic signed [15:0] x_data,
    output logic [8:0]         g_addr,      // g_data arrives one cycle later
    input  logic signed [15:0] g_data,
    output logic               div_start,   // computes 2**46 / div_den
    output logic [22:0]        div_den,
    input  logic               div_done,
    input  logic [40:0]        div_quot,
    output logic               out_valid,
    output logic [5:0]         out_index,
    output logic signed [7:0]  out_value,
    output logic               done
);
    typedef enum logic [2:0] {IDLE, SUM, SUM_WAIT, ROOT, DIVIDE, SCALE, SCALE_WAIT} state_t;
    state_t state;
    logic [5:0]         index;
    logic signed [15:0] x1;
    logic signed [31:0] square2;
    logic [37:0]        sum;
    logic [2:1]         sum_valid;
    logic [3:1]         valid;
    logic [5:0]         index_q [1:3];
    logic signed [57:0] scaled2;
    logic signed [15:0] gain2;
    logic signed [63:0] scaled3;
    logic               root_start, root_done;

    assign x_addr  = index;
    assign g_addr  = g_base + 9'(index);

    // the root has 4 fraction bits, hence the extra factor of 2**8
    isqrt #(.R(23)) u_isqrt (.clk, .rst, .start(root_start), .value({sum, 8'd0}),
                             .done(root_done), .root(div_den));
    assign div_start = root_done;

    always_ff @(posedge clk) begin
        root_start <= 1'b0;
        x1        <= x_data;
        square2   <= 32'(x1) * 32'(x1);
        sum_valid <= {sum_valid[1], state == SUM};
        if (state == IDLE) sum <= 38'(NORM_EPS);
        else if (sum_valid[2]) sum <= sum + 38'(unsigned'(square2));

        valid      <= {valid[2:1], state == SCALE};
        index_q[1] <= index;
        index_q[2] <= index_q[1];
        index_q[3] <= index_q[2];
        scaled2    <= 58'(x1) * 58'($signed({1'b0, div_quot}));
        gain2      <= g_data;
        scaled3    <= 64'(scaled2) * 64'(gain2);
        out_valid  <= valid[3];
        out_index  <= index_q[3];
        out_value  <= 8'(clamp(round_shift(scaled3, 6'd42 + shift), 64'sd127));
        done       <= out_valid && out_index == 6'(D - 1);

        case (state)
            IDLE: if (start) begin state <= SUM; index <= '0; end
            SUM: begin
                index <= index + 1'b1;
                if (index == 6'(D - 1)) state <= SUM_WAIT;
            end
            SUM_WAIT: if (sum_valid == '0) begin state <= ROOT; root_start <= 1'b1; end
            ROOT:   if (root_done) state <= DIVIDE;
            DIVIDE: if (div_done) begin state <= SCALE; index <= '0; end
            SCALE: begin
                index <= index + 1'b1;
                if (index == 6'(D - 1)) state <= SCALE_WAIT;
            end
            SCALE_WAIT: if (done) state <= IDLE;
            default: state <= IDLE;
        endcase
        if (rst) begin
            state      <= IDLE;
            root_start <= 1'b0;
            sum_valid  <= '0;
            valid      <= '0;
            out_valid  <= 1'b0;
            done       <= 1'b0;
        end
    end
endmodule
