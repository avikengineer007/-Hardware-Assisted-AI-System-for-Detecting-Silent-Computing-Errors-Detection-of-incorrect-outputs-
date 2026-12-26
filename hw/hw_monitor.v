// Synthesizable Verilog-2001 Hardware Monitor for Silent Data Corruption (SDC) Detection
// Features:
//  1. Mod-3 residue checker on 32-bit arithmetic (add / mul)
//  2. Parity checker on 32-bit data bus
//  3. Signed range guard [range_min, range_max]
//  4. Event counters for residue, parity, range errors and total operations

module hw_monitor (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        valid_in,

    // Arithmetic unit signals
    input  wire [31:0] op_a,
    input  wire [31:0] op_b,
    input  wire [31:0] op_res,
    input  wire        op_is_mul, // 0: add, 1: mul

    // Data path signals
    input  wire [31:0] bus_data,
    input  wire        bus_parity, // expected even parity of bus_data

    // Range guard bounds (signed)
    input  wire signed [31:0] range_min,
    input  wire signed [31:0] range_max,

    // Alert & counter outputs
    output reg         alert_residue,
    output reg         alert_parity,
    output reg         alert_range,
    output wire        alert_any,
    output reg  [31:0] cnt_residue_err,
    output reg  [31:0] cnt_parity_err,
    output reg  [31:0] cnt_range_err,
    output reg  [31:0] cnt_total_ops
);

    wire [1:0] res_a = op_a % 32'd3;
    wire [1:0] res_b = op_b % 32'd3;
    wire [1:0] res_r = op_res % 32'd3;

    wire [2:0] sum_res = {1'b0, res_a} + {1'b0, res_b};
    wire [3:0] mul_res = res_a * res_b;
    wire [1:0] expected_res = op_is_mul ? (mul_res % 4'd3) : (sum_res % 3'd3);

    wire calc_parity = ^bus_data;
    wire signed [31:0] bus_signed = bus_data;
    wire range_bad = (bus_signed < range_min) || (bus_signed > range_max);

    assign alert_any = alert_residue | alert_parity | alert_range;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            alert_residue   <= 1'b0;
            alert_parity    <= 1'b0;
            alert_range     <= 1'b0;
            cnt_residue_err <= 32'd0;
            cnt_parity_err  <= 32'd0;
            cnt_range_err   <= 32'd0;
            cnt_total_ops   <= 32'd0;
        end else if (valid_in) begin
            cnt_total_ops <= cnt_total_ops + 32'd1;

            if (expected_res != res_r) begin
                alert_residue   <= 1'b1;
                cnt_residue_err <= cnt_residue_err + 32'd1;
            end else begin
                alert_residue   <= 1'b0;
            end

            if (calc_parity != bus_parity) begin
                alert_parity   <= 1'b1;
                cnt_parity_err <= cnt_parity_err + 32'd1;
            end else begin
                alert_parity   <= 1'b0;
            end

            if (range_bad) begin
                alert_range   <= 1'b1;
                cnt_range_err <= cnt_range_err + 32'd1;
            end else begin
                alert_range   <= 1'b0;
            end
        end else begin
            alert_residue <= 1'b0;
            alert_parity  <= 1'b0;
            alert_range   <= 1'b0;
        end
    end

endmodule
