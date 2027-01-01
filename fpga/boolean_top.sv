// Top level for the RealDigital Boolean Board (Spartan-7 XC7S50-CSGA324).
module boolean_top (
    input  logic        clk,            // 100 MHz
    input  logic [0:0]  btn,            // BTN0: reset
    input  logic [3:0]  sw,             // sampling temperature, in eighths
    output logic [15:0] led,
    input  logic        UART_rxd,
    output logic        UART_txd
);
    // 100 MHz * 10 / 20 = 50 MHz
    logic clk_fb, clk_core_raw, clk_core, locked;
    /* verilator lint_off PINMISSING */
    MMCME2_BASE #(
        .CLKIN1_PERIOD(10.0), .CLKFBOUT_MULT_F(10.0), .CLKOUT0_DIVIDE_F(20.0)
    ) u_mmcm (
        .CLKIN1(clk), .CLKFBIN(clk_fb), .CLKFBOUT(clk_fb), .CLKOUT0(clk_core_raw),
        .LOCKED(locked), .RST(1'b0), .PWRDWN(1'b0));
    /* verilator lint_on PINMISSING */
    BUFG u_bufg (.I(clk_core_raw), .O(clk_core));

    // bring the button, switches and lock signal into the core clock
    (* ASYNC_REG = "TRUE" *) logic [5:0] sync1, sync2;
    logic rst;
    always_ff @(posedge clk_core) begin
        sync1 <= {sw, btn[0], locked};
        sync2 <= sync1;
        rst   <= sync2[1] || !sync2[0];
    end

    logic       busy;
    logic [6:0] last_char;
    tinylm_uart u_uart (
        .clk(clk_core), .rst, .rxd(UART_rxd), .txd(UART_txd),
        .temperature(sync2[5:2]), .busy, .last_char);
    assign led = {busy, 4'd0, sync2[5:2], last_char};
endmodule
