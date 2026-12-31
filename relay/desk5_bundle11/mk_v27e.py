"""mk_v27e.py IN OUT (H12): Q fit 3-45 Hz as default of the high band (desk 1 D6); after mk_v27d. Without FD_BAND=high: bitwise."""
import sys
s = open(sys.argv[1]).read()
for a, b in (("'5,24' if BAND == 'high' else '6,24'", "'3,45' if BAND == 'high' else '6,24'"),
             ("# FULL_MPI_v27d.py: +", "# FULL_MPI_v27e.py: FD_BAND=high fits Q over 3-45 Hz\n# FULL_MPI_v27d.py: +")):
    assert s.count(a) == 1, a
    s = s.replace(a, b)
open(sys.argv[2], 'w').write(s)
