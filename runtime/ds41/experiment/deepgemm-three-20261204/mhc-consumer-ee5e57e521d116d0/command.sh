set -eu
echo '3bc2fc0f52d30b651f91ce902c2b29c0253ea1774a1be82aaff9abc75bf5c20d  /usr/local/lib/python3.10/dist-packages/deepgemm/_k_gfx936.cpython-310-x86_64-linux-gnu.so' | sha256sum -c -

cc=$(command -v hipcc || echo /opt/dtk/hip/bin/hipcc)
for v in 0 1; do
 "$cc" -std=c++17 -O3 --offload-arch=gfx936 -DDG_NEW_CONSUMER=$v -DDG_SHIFTED4=1 -Ddeepgemm=dg_native_main_mhc_$v -fPIC -shared -fvisibility=hidden mhc.hip -ldl -o mhc-0-$v.so
done
sha256sum *.so > sums.txt
