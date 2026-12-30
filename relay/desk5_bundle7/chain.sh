# v27j -> stage 1; usage: bash chain.sh   (all builders and FULL_MPI_v27j.py in the current folder)
set -e
p=FULL_MPI_v27j.py; i=0
for b in mk_v27m mk_fp16 mk_v27s mk_v27q mk_v27w mk_v27r mk_v27x mk_v27f1 mk_v27f2; do
  i=$((i+1)); o=stage1_$i.py; python3 $b.py $p $o; echo "$i $b.py $(md5sum < $b.py | cut -c1-8) -> $(md5sum < $o | cut -c1-8)"; p=$o
done
cp $p FULL_MPI_v27stage1.py; md5sum FULL_MPI_v27stage1.py
