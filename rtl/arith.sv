// floor(num / den), one bit per cycle. den must not be zero.
module divider #(
    parameter int N = 47,
    parameter int M = 23
) (
    input  logic         clk,
    input  logic         rst,
    input  logic         start,
    input  logic [N-1:0] num,
    input  logic [M-1:0] den,
    output logic         done,
    output logic [N-1:0] quot
);
    localparam int CW = $clog2(N);
    logic [M-1:0]         rem, den_q;
    logic [M:0]           trial;
    logic [CW-1:0]        count;
    logic                 busy;

    assign trial = {rem, quot[N-1]};
    always_ff @(posedge clk) begin
        done <= 1'b0;
        if (rst) busy <= 1'b0;
        else if (start) begin
            busy  <= 1'b1;
            quot  <= num;               // numerator shifts out as the quotient shifts in
            den_q <= den;
            rem   <= '0;
            count <= CW'(N - 1);
        end else if (busy) begin
            if (trial >= {1'b0, den_q}) begin
                rem  <= M'(trial - {1'b0, den_q});
                quot <= {quot[N-2:0], 1'b1};
            end else begin
                rem  <= trial[M-1:0];
                quot <= {quot[N-2:0], 1'b0};
            end
            count <= count - 1'b1;
            if (count == '0) begin
                busy <= 1'b0;
                done <= 1'b1;
            end
        end
    end
endmodule

// floor(sqrt(value)), one result bit per cycle.
module isqrt #(
    parameter int R = 23                // result bits; the input has 2*R
) (
    input  logic           clk,
    input  logic           rst,
    input  logic           start,
    input  logic [2*R-1:0] value,
    output logic           done,
    output logic [R-1:0]   root
);
    localparam int CW = $clog2(R);
    logic [2*R-1:0]       v;
    logic [R+1:0]         rem, trial_rem, trial_sub;
    logic [CW-1:0]        count;
    logic                 busy;

    assign trial_rem = {rem[R-1:0], v[2*R-1 -: 2]};
    assign trial_sub = {root, 2'b01};
    always_ff @(posedge clk) begin
        done <= 1'b0;
        if (rst) busy <= 1'b0;
        else if (start) begin
            busy  <= 1'b1;
            v     <= value;
            rem   <= '0;
            root  <= '0;
            count <= CW'(R - 1);
        end else if (busy) begin
            v <= v << 2;
            if (trial_rem >= trial_sub) begin
                rem  <= trial_rem - trial_sub;
                root <= {root[R-2:0], 1'b1};
            end else begin
                rem  <= trial_rem;
                root <= {root[R-2:0], 1'b0};
            end
            count <= count - 1'b1;
            if (count == '0) begin
                busy <= 1'b0;
                done <= 1'b1;
            end
        end
    end
endmodule
