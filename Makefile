# Problema 1: Contador de palabras
# make            -> compila generador, secuencial, openmp y mpi
# make cuda       -> compila la version CUDA (requiere nvcc)
# make datos      -> genera palabras.txt (10,500,000 palabras)
# make comparar   -> verifica que las 4 versiones dieron el mismo resultado

CXX      = g++
MPICXX   = mpicxx
NVCC     = nvcc
FLAGS    = -O2 -std=c++17

all: generador_bin secuencial_bin openmp_bin mpi_bin

generador_bin: generador/generador.cpp
	$(CXX) -O2 -fopenmp $< -o $@

secuencial_bin: secuencial/secuencial.cpp
	$(CXX) $(FLAGS) $< -o $@

openmp_bin: openmp/openmp.cpp
	$(CXX) $(FLAGS) -fopenmp $< -o $@

mpi_bin: mpi/mpi.cpp
	$(MPICXX) $(FLAGS) $< -o $@

cuda: cuda/cuda.cu
	$(NVCC) -O3 $< -o cuda_bin

datos: generador_bin
	./generador_bin palabras.txt 10500000

comparar:
	@for f in resultados_openmp.txt resultados_mpi.txt resultados_cuda.txt; do \
		if [ -f $$f ]; then \
			if diff -q resultados_secuencial.txt $$f > /dev/null; then echo "$$f: IGUAL al secuencial"; \
			else echo "$$f: DIFERENTE"; fi; \
		else echo "$$f: no existe todavia"; fi; \
	done

clean:
	rm -f generador_bin secuencial_bin openmp_bin mpi_bin cuda_bin resultados_*.txt

.PHONY: all cuda datos comparar clean
