#!/bin/sh
# Build the Boolean Board bitstream with open-source tools. No Vivado needed.
#
#   pip install apio && apio packages install    (once, about 3.5 GB)
#   sh fpga/build_open.sh
set -e
PKG="${APIO_HOME:-$HOME/.apio}/packages"
YOSYS="$PKG/oss-cad-suite/bin/yosys"
XC7="$PKG/openxc7"
PART=xc7s50csga324-1        # slowest speed grade, so the result works on all of them
DB="$XC7/share/nextpnr/external/prjxray-db/spartan7"

if [ ! -x "$YOSYS" ] || [ ! -x "$XC7/bin/nextpnr-xilinx" ]; then
    echo "Tools not found in $PKG. Run: pip install apio && apio packages install" >&2
    exit 1
fi
cd "$(dirname "$0")/.."
OUT=fpga/out
mkdir -p $OUT
rm -f $OUT/tinylm.bit

SOURCES=""
for f in tinylm_params tinylm_pkg memories arith mac_engine norm_unit softmax_mix tinylm uart sampler tinylm_uart; do
    SOURCES="$SOURCES rtl/$f.sv"
done

echo "1/3 synthesis"
"$YOSYS" -m slang -q -l $OUT/synthesis.log -p "
    read_slang --top tinylm_uart $SOURCES;
    read_verilog -sv fpga/boolean_top.sv;
    synth_xilinx -family xc7 -top boolean_top -flatten;
    check -assert;
    write_json $OUT/tinylm.json"

echo "2/3 place and route"
# fails if the design cannot run at 50 MHz
"$XC7/bin/nextpnr-xilinx" -q --device $PART --freq 50 -o xdc=fpga/boolean.xdc \
    --json $OUT/tinylm.json -o fasm=$OUT/tinylm.fasm --report $OUT/report.json -l $OUT/place_and_route.log
grep "Max frequency for clock 'clk_core'" $OUT/place_and_route.log | tail -1

echo "3/3 bitstream"
"$XC7/bin/fasm2frames" --part $PART --db-root "$DB" $OUT/tinylm.fasm > $OUT/tinylm.frames
"$XC7/bin/xc7frames2bit" --part_file "$DB/$PART/part.yaml" --part_name $PART \
    --frm_file $OUT/tinylm.frames --output_file $OUT/tinylm.bit
rm -f $OUT/tinylm.json $OUT/tinylm.frames
echo "wrote $OUT/tinylm.bit"
