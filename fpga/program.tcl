# Load the bitstream onto a Boolean Board plugged into this computer.
#
#   vivado -mode batch -source fpga/program.tcl
#
# The FPGA forgets it when powered off.
cd [file normalize [file join [file dirname [info script]] ..]]
open_hw_manager
connect_hw_server
open_hw_target
set device [lindex [get_hw_devices xc7s50*] 0]
if {$device eq ""} {
    puts "ERROR: no XC7S50 found. Check the USB cable and the power switch."
    exit 1
}
current_hw_device $device
set_property PROGRAM.FILE fpga/out/tinylm.bit $device
program_hw_devices $device
puts "RESULT programmed $device"
