// Matrix-vector product with 16 multipliers, followed by a rescale of each row.
//
// Every matrix in the model runs through here, and so do two special cases:
//   elementwise: row i is just weight i, used to load an embedding
//   raw:         the rescale is skipped, used for attention scores
// All settings must stay stable from start until done.
module mac_engine
    import tinylm_params::*;
    import tinylm_pkg::*;
(
    input  logic               clk,
    input  logic               rst,
    input  logic               start,
    input  logic [12:0]        w_base,      // first weight word
    input  logic [3:0]         last_word,   // words per row - 1
    input  logic [7:0]         last_row,    // rows - 1
    input  logic               elementwise,
    input  logic               raw,
    input  logic [10:0]        s_base,      // first rescale entry
    input  logic               s_hold,      // use the same rescale for every row
    // operands: src belongs to this cycle's word; w_data arrives one cycle later
    output logic [7:0]         row,
    output logic [3:0]         word,
    output logic [12:0]        w_addr,
    input  logic [LANES*9-1:0] src,
    input  logic [LANES*8-1:0] w_data,
    output logic [10:0]        s_addr,
    input  logic [23:0]        s_data,
    // one result per row
    output logic               out_valid,
    output logic [7:0]         out_row,
    output logic signed [47:0] out_value,
    output logic               done
);
    logic active, row_end;
    assign row_end = (word == last_word);

    always_ff @(posedge clk) begin
        if (rst) active <= 1'b0;
        else if (start) begin
            active <= 1'b1;
            row    <= '0;
            word   <= '0;
            w_addr <= w_base;
        end else if (active) begin
            word <= row_end ? '0 : word + 1'b1;
            if (row_end) row <= row + 1'b1;
            if (row_end && row == last_row) active <= 1'b0;
            if (!elementwise || row[3:0] == 4'd15) w_addr <= w_addr + 1'b1;
        end
    end

    // pipeline: 1 operands, 2 products, 3 lane sum, 4 row total, 5 multiply, 6 shift
    logic [6:1] valid;                      // from stage 4 on: a finished row
    logic [3:1] first, last;
    logic [7:0] row_q [1:5];
    logic [LANES*9-1:0]  src1;
    logic signed [16:0]  prod2 [0:LANES-1];
    logic signed [21:0]  lane_sum, sum3;
    logic signed [25:0]  total4;
    logic signed [47:0]  scaled5;
    logic [5:0]          shift5;
    logic [15:0]         mult4;
    logic [5:0]          shift4;

    always_comb begin
        lane_sum = '0;
        for (int i = 0; i < LANES; i++) lane_sum = lane_sum + 22'(prod2[i]);
    end
    assign s_addr = s_hold ? s_base : s_base + 11'(row_q[3]);
    assign mult4  = raw ? 16'd2 : s_data[23:8];     // (2v + 1) >> 1 is exactly v
    assign shift4 = raw ? 6'd1 : s_data[5:0];

    always_ff @(posedge clk) begin
        if (rst) valid <= '0;
        else valid <= {valid[5:4], valid[3] & last[3], valid[2:1], active};
        first <= {first[2:1], word == '0};
        last  <= {last[2:1], row_end};
        row_q[1] <= row;
        for (int i = 2; i <= 5; i++) row_q[i] <= row_q[i-1];

        for (int i = 0; i < LANES; i++) begin
            src1[9*i +: 9] <= elementwise ? 9'(row[3:0] == 4'(i)) : src[9*i +: 9];
            prod2[i] <= $signed(src1[9*i +: 9]) * $signed(w_data[8*i +: 8]);
        end
        sum3 <= lane_sum;
        if (valid[3]) total4 <= first[3] ? 26'(sum3) : total4 + 26'(sum3);
        scaled5   <= 48'(total4) * 48'($signed({1'b0, mult4}));
        shift5    <= shift4;
        out_value <= 48'(round_shift(64'(scaled5), shift5));
        out_row   <= row_q[5];
        done      <= !rst && valid[6] && out_row == last_row;
    end
    assign out_valid = valid[6];
endmodule
