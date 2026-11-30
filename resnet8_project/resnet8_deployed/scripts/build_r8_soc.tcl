# Vivado 2024.2 batch build of the full-network R8 accelerator SoC for KV260.
#   vivado -mode batch -source scripts/build_r8_soc.tcl -tclargs <fresh_build_dir> [jobs]
# Creates a NEW project (PS + AXI DMA + r8_axi_bd + interrupts), synthesizes,
# implements, gates on setup/hold timing, writes the bitstream and XSA and
# copies them with reports into r8_fpga/hardware/.
set root [file normalize [file join [file dirname [info script]] ..]]
set tpu  [file normalize [file join $root .. brainstorming conv0 arch3_ws_tpu_27x26 rtl]]
if {$argc < 1} {error "usage: -tclargs <fresh_build_dir> [jobs]"}
set build [file normalize [lindex $argv 0]]
set jobs [expr {$argc > 1 ? [lindex $argv 1] : 8}]
if {[file exists $build]} {error "Output directory already exists: $build"}
set out [file join $root hardware]
set rpt [file join $out reports]
file mkdir $rpt

set boards [get_board_parts -quiet *kv260_som*]
if {[llength $boards] == 0} {error "KV260 board files are required for the PS DDR/MIO preset."}
set board [lindex [lsort -dictionary $boards] end]
create_project r8_soc $build -part xck26-sfvc784-2LV-c
set_property board_part $board [current_project]
puts "R8: board preset $board"

set srcs {}
foreach f {ws_pkg.sv ws_pe.sv ws_column.sv ws_array.sv ws_skew.sv ws_mxu.sv} {lappend srcs [file join $tpu $f]}
foreach f {r8_pkg.sv r8_sdp_ram.sv r8_ppu.sv r8_core.sv r8_axi_top.sv} {lappend srcs [file join $root rtl $f]}
add_files -norecurse $srcs
add_files -norecurse [file join $root rtl r8_axi_bd.v]
set_property file_type SystemVerilog [get_files *.sv]
update_compile_order -fileset sources_1

create_bd_design system
create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:* ps
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} [get_bd_cells ps]
set_property -dict [list CONFIG.PSU__USE__M_AXI_GP0 {1} CONFIG.PSU__MAXIGP0__DATA_WIDTH {128} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} CONFIG.PSU__USE__M_AXI_GP2 {0} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} CONFIG.PSU__SAXIGP2__DATA_WIDTH {128} \
    CONFIG.PSU__USE__IRQ0 {1} \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100} \
    CONFIG.PSU__FPGA_PL1_ENABLE {1} CONFIG.PSU__CRL_APB__PL1_REF_CTRL__FREQMHZ {200}] [get_bd_cells ps]
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma:* dma
set_property -dict [list CONFIG.c_include_sg {0} CONFIG.c_include_mm2s {1} CONFIG.c_include_s2mm {1} \
    CONFIG.c_addr_width {64} CONFIG.c_sg_length_width {23} \
    CONFIG.c_m_axi_mm2s_data_width {256} CONFIG.c_m_axi_s2mm_data_width {256} \
    CONFIG.c_m_axis_mm2s_tdata_width {256} CONFIG.c_s_axis_s2mm_tdata_width {256} \
    CONFIG.c_mm2s_burst_size {16} CONFIG.c_s2mm_burst_size {16} \
    CONFIG.c_include_mm2s_dre {0} CONFIG.c_include_s2mm_dre {0}] [get_bd_cells dma]
create_bd_cell -type module -reference r8_axi_bd accelerator
foreach bus {S_AXI S_AXIS M_AXIS} {
    if {[llength [get_bd_intf_pins -quiet accelerator/$bus]] != 1} {error "Interface $bus not recognized"}
}
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:* ctrl
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {2}] [get_bd_cells ctrl]
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:* memory
set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1} CONFIG.NUM_CLKS {2}] [get_bd_cells memory]
create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:* reset
set_property CONFIG.C_EXT_RESET_HIGH 0 [get_bd_cells reset]
create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:* one
set_property CONFIG.CONST_VAL 1 [get_bd_cells one]
create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat:* irqs
set_property CONFIG.NUM_PORTS {3} [get_bd_cells irqs]

connect_bd_intf_net [get_bd_intf_pins ps/M_AXI_HPM0_FPD] [get_bd_intf_pins ctrl/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins ctrl/M00_AXI] [get_bd_intf_pins accelerator/S_AXI]
connect_bd_intf_net [get_bd_intf_pins ctrl/M01_AXI] [get_bd_intf_pins dma/S_AXI_LITE]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXI_MM2S] [get_bd_intf_pins memory/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXI_S2MM] [get_bd_intf_pins memory/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins memory/M00_AXI] [get_bd_intf_pins ps/S_AXI_HP0_FPD]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXIS_MM2S] [get_bd_intf_pins accelerator/S_AXIS]
connect_bd_intf_net [get_bd_intf_pins accelerator/M_AXIS] [get_bd_intf_pins dma/S_AXIS_S2MM]
foreach pin {ps/maxihpm0_fpd_aclk dma/s_axi_lite_aclk dma/m_axi_mm2s_aclk dma/m_axi_s2mm_aclk ctrl/aclk memory/aclk accelerator/aclk reset/slowest_sync_clk} {
    connect_bd_net [get_bd_pins ps/pl_clk0] [get_bd_pins $pin]
}
connect_bd_net [get_bd_pins ps/pl_clk1] [get_bd_pins memory/aclk1] [get_bd_pins ps/saxihp0_fpd_aclk]
connect_bd_net [get_bd_pins ps/pl_resetn0] [get_bd_pins reset/ext_reset_in]
connect_bd_net [get_bd_pins one/dout] [get_bd_pins reset/dcm_locked]
foreach pin {dma/axi_resetn ctrl/aresetn memory/aresetn accelerator/aresetn} {
    connect_bd_net [get_bd_pins reset/peripheral_aresetn] [get_bd_pins $pin]
}
# pl_ps_irq0[0] = MM2S, [1] = S2MM, [2] = accelerator  (GIC SPI 89, 90, 91)
connect_bd_net [get_bd_pins dma/mm2s_introut] [get_bd_pins irqs/In0]
connect_bd_net [get_bd_pins dma/s2mm_introut] [get_bd_pins irqs/In1]
connect_bd_net [get_bd_pins accelerator/irq] [get_bd_pins irqs/In2]
connect_bd_net [get_bd_pins irqs/dout] [get_bd_pins ps/pl_ps_irq0]

assign_bd_address
set accseg [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps/Data] -filter {NAME =~ *accelerator*}]
set dmaseg [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps/Data] -filter {NAME =~ *dma*}]
if {[llength $accseg]!=1 || [llength $dmaseg]!=1} {error "Unexpected control address segments"}
set_property offset 0xA0000000 $accseg
set_property range 64K $accseg
set_property offset 0xA0010000 $dmaseg
set_property range 64K $dmaseg
validate_bd_design
save_bd_design
set fh [open [file join $rpt address_map.txt] w]
foreach space [get_bd_addr_spaces] {
    foreach seg [get_bd_addr_segs -quiet -of_objects $space] {
        puts $fh "[get_property NAME $space]\t[get_property NAME $seg]\t[get_property OFFSET $seg]\t[get_property RANGE $seg]"
    }
}
close $fh
generate_target all [get_files system.bd]
set wrapper [make_wrapper -files [get_files system.bd] -top]
add_files -norecurse $wrapper
set_property top system_wrapper [current_fileset]
update_compile_order -fileset sources_1

proc r8_run_ok {run} {
    if {[get_property PROGRESS [get_runs $run]] ne "100%"} {
        error "$run failed: [get_property STATUS [get_runs $run]]. Inspect its runme.log."
    }
}
launch_runs synth_1 -jobs $jobs
wait_on_run synth_1
r8_run_ok synth_1
open_run synth_1
report_utilization -hierarchical -file [file join $rpt utilization_synth_hier.rpt]
report_utilization -file [file join $rpt utilization_synth.rpt]
close_design
launch_runs impl_1 -to_step route_design -jobs $jobs
wait_on_run impl_1
r8_run_ok impl_1
open_run impl_1
report_utilization -file [file join $rpt utilization_route.rpt]
report_utilization -hierarchical -hierarchical_depth 4 -file [file join $rpt utilization_route_hier.rpt]
report_timing_summary -report_unconstrained -max_paths 20 -file [file join $rpt timing_route.rpt]
report_clocks -file [file join $rpt clocks.rpt]
report_clock_interaction -file [file join $rpt clock_interaction.rpt]
report_cdc -details -file [file join $rpt cdc.rpt]
report_drc -file [file join $rpt drc.rpt]
report_methodology -file [file join $rpt methodology.rpt]
report_power -file [file join $rpt power.rpt]
check_timing -verbose -file [file join $rpt check_timing.rpt]
set wns [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
set whs [get_property SLACK [get_timing_paths -delay_type min -max_paths 1]]
set fh [open [file join $rpt timing_gate.txt] w]
puts $fh "setup WNS $wns ns\nhold WHS $whs ns"
close $fh
if {$wns < 0 || $whs < 0} {error "Timing not met (setup $wns, hold $whs). See $rpt/timing_route.rpt. No bitstream."}
close_design
launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
r8_run_ok impl_1
set bit [file join [get_property DIRECTORY [get_runs impl_1]] system_wrapper.bit]
if {![file exists $bit]} {error "Bitstream missing: $bit"}
file copy -force $bit [file join $out r8_kv260.bit]
open_run impl_1
write_hw_platform -fixed -include_bit -force -file [file join $out r8_kv260.xsa]
puts "R8_SOC_BUILT setup=$wns hold=$whs out=$out"
