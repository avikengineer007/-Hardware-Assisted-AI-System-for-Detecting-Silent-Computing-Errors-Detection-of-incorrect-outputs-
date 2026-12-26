// Verilator C++ testbench for hw_monitor.v
#include "Vhw_monitor.h"
#include "verilated.h"
#include <cassert>
#include <cstdint>
#include <iostream>

static uint8_t even_parity(uint32_t x) {
    return __builtin_parity(x) & 1;
}

static void tick(Vhw_monitor* dut) {
    dut->clk = 0;
    dut->eval();
    dut->clk = 1;
    dut->eval();
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vhw_monitor* dut = new Vhw_monitor;

    dut->rst_n = 0;
    dut->valid_in = 0;
    dut->range_min = -1000;
    dut->range_max = 1000;
    tick(dut);
    dut->rst_n = 1;

    // 1. Clean addition: 10 + 20 = 30
    dut->valid_in = 1;
    dut->op_a = 10;
    dut->op_b = 20;
    dut->op_res = 30;
    dut->op_is_mul = 0;
    dut->bus_data = 30;
    dut->bus_parity = even_parity(30);
    tick(dut);
    assert(dut->alert_any == 0);

    // 2. Residue error: 10 + 20 = 31 (off by 1)
    dut->op_res = 31;
    dut->bus_data = 31;
    dut->bus_parity = even_parity(31);
    tick(dut);
    assert(dut->alert_residue == 1);

    // 3. Parity error
    dut->op_res = 30;
    dut->bus_data = 30;
    dut->bus_parity = even_parity(30) ^ 1;
    tick(dut);
    assert(dut->alert_parity == 1);

    // 4. Range error
    dut->bus_data = 5000;
    dut->bus_parity = even_parity(5000);
    tick(dut);
    assert(dut->alert_range == 1);

    // 5. Blind spot: +3 error on mod-3 residue (10 + 20 = 33)
    dut->op_res = 33;
    dut->bus_data = 33;
    dut->bus_parity = even_parity(33);
    tick(dut);
    assert(dut->alert_residue == 0); // Documented mod-3 blind spot

    std::cout << "Verilator hw_monitor testbench PASSED. Total ops=" << dut->cnt_total_ops << std::endl;
    delete dut;
    return 0;
}
