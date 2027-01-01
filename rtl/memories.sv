// ROM with a registered output: data appears one cycle after the address.
module rom #(
    parameter int WIDTH = 8,
    parameter int DEPTH = 16,
    parameter FILE = ""
) (
    input  logic                     clk,
    input  logic [$clog2(DEPTH)-1:0] addr,
    output logic [WIDTH-1:0]         data
);
    logic [WIDTH-1:0] mem [0:DEPTH-1];
    initial $readmemh(FILE, mem);
    always_ff @(posedge clk) data <= mem[addr];
endmodule

// RAM that writes one byte and reads a whole word, with a registered output.
module cache_ram #(
    parameter int LANES = 16,
    parameter int DEPTH = 512
) (
    input  logic                     clk,
    input  logic                     we,
    input  logic [$clog2(DEPTH)-1:0] waddr,
    input  logic [$clog2(LANES)-1:0] wlane,
    input  logic [7:0]               wdata,
    input  logic [$clog2(DEPTH)-1:0] raddr,
    output logic [8*LANES-1:0]       rdata
);
    logic [8*LANES-1:0] mem [0:DEPTH-1];
    always_ff @(posedge clk) begin
        if (we) mem[waddr][8*wlane +: 8] <= wdata;
        rdata <= mem[raddr];
    end
endmodule
