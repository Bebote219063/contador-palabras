#!/bin/bash
# Ejecuta la version MPI en los nodos de hosts.txt (un proceso por nodo).
# Uso (en nodo1, dentro de ~/mpi):  ./correr.sh
echo "Nodos del cluster:"
for ip in $(awk '{print $1}' hosts.txt); do echo -n "  $ip -> "; ssh $ip hostname; done
mpirun.openmpi --hostfile hosts.txt -np 4 --map-by node \
  --mca btl_tcp_if_include enp0s3 --prtemca oob_tcp_if_include enp0s3 \
  ./mpi palabras.txt
