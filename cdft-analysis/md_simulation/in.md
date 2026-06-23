units       metal
atom_style  atomic
boundary    p p p

read_data       ./equi_atomic.data

group           groupO type 1
group           groupH type 2

mass            1 16.000000
mass            2 1.00784


variable      temperature equal 700.0


# --------------------- for defining the potential ---------------------

pair_style      deepmd /work/e89/e89/annabui/mlpotentials/scan-water/graph-compressed.pb
pair_coeff      * *

neigh_modify    every 1 delay 0 check yes

reset_timestep  0
timestep    0.0005

# --------------------- simulation/thermostat details ---------------------



thermo          10000
thermo_style    custom step etotal pe ke density press temp
thermo_modify   flush yes


variable      timeequil equal  30000
variable      timerun equal   10000000
variable      tdamp equal   0.05



# --------------------- simulation/thermostat details ---------------------


neighbor 2.0 bin
neigh_modify delay 5 every 1 check yes

run_style verlet


variable      dt equal 0.0005
timestep      ${dt}

variable      timeequil equal  30000
variable      timerun equal   10000000
variable      tdamp equal   0.05

# --------------------- output style ---------------------

thermo           10000
thermo_style  custom step etotal pe ke density press temp
thermo_modify flush yes

# --------------------- equilibration  ---------------------


velocity all create ${temperature} 432567 dist uniform loop geom

fix NVT all nvt temp ${temperature} ${temperature} ${tdamp}


fix wallloO groupO wall/lj93 zlo 10.0 0.082926 3.59007 10.0 pbc yes
fix wallhiO groupO wall/lj93 zhi 30.0 0.082926 3.59007 10.0 pbc yes



run        ${timeequil}
reset_timestep 0
#timestep 1
#write_data equi.data

# -----------------------------  collect trajectory -------------------------------


compute ave_groupH groupH chunk/atom bin/1d z 0.0 0.02
fix avegroupH groupH ave/chunk 1 1000 1000 ave_groupH density/number norm sample file md_densityH.out ave running overwrite

compute ave_groupO groupO chunk/atom bin/1d z 0.0 0.02
fix avegroupO groupO ave/chunk 1 1000 1000 ave_groupO density/number norm sample file md_densityO.out ave running overwrite

#dump 1 all custom 100000 md.lammpstrj id type xu yu zu


# ------------------------------- run -----------------------------
run          ${timerun}
#write_data prod.data
