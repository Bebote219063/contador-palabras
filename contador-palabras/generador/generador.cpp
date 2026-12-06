// =====================================================================
//  Trabajo final - Problema 1: Contador de palabras
//  GENERADOR PARALELO (OpenMP) del archivo de entrada palabras.txt
//
//  Compilar:  g++ -O2 -fopenmp generador.cpp -o generador
//  Uso:       ./generador [archivo_salida] [total_palabras]
//             (por defecto: palabras.txt  10500000)
//
//  Las palabras se generan en paralelo con OpenMP. Cada palabra depende
//  solo de su posicion i (no de la semilla de cada hilo), asi que el
//  archivo sale IDENTICO sin importar cuantos hilos tenga la maquina.
//  Ese mismo archivo se usa en las 4 modalidades.
// =====================================================================
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cstdlib>
#include <omp.h>

// Mezcla de bits (splitmix64): numero pseudoaleatorio a partir de i
static inline unsigned long long mezclar(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

int main(int argc, char* argv[]) {
    const char* salida = (argc > 1) ? argv[1] : "palabras.txt";
    const int TOTAL_PALABRAS = (argc > 2) ? std::atoi(argv[2]) : 10500000;

    const char* vocabulario[] = {
        "paralela", "programacion", "hilo", "proceso", "memoria",
        "nucleo", "gpu", "cuda", "openmp", "mpi",
        "nodo", "red", "latencia", "rendimiento", "speedup",
        "eficiencia", "datos", "arreglo", "archivo", "tiempo"
    };
    const int NUM_VOCAB = 20;

    std::vector<unsigned char> indice(TOTAL_PALABRAS);

    std::cout << "Generando " << TOTAL_PALABRAS << " palabras en paralelo con "
              << omp_get_max_threads() << " hilos...\n";
    double inicio = omp_get_wtime();

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < TOTAL_PALABRAS; ++i) {
        indice[i] = (unsigned char)(mezclar((unsigned long long)i + 1234ULL) % NUM_VOCAB);
    }

    double fin = omp_get_wtime();
    std::cout << "Generadas en memoria en " << (fin - inicio) << " segundos.\n";
    std::cout << "Guardando en " << salida << "...\n";

    // Se arma el texto completo en memoria y se escribe de una sola vez
    std::string texto;
    texto.reserve((size_t)TOTAL_PALABRAS * 10);
    for (int i = 0; i < TOTAL_PALABRAS; ++i) {
        texto += vocabulario[indice[i]];
        texto += (i % 20 == 19) ? '\n' : ' ';   // 20 palabras por renglon
    }

    std::ofstream archivo(salida, std::ios::binary);
    if (!archivo.is_open()) {
        std::cout << "Error: no se pudo crear " << salida << "\n";
        return 1;
    }
    archivo.write(texto.data(), (std::streamsize)texto.size());
    archivo.close();

    std::cout << "Archivo " << salida << " creado (" << texto.size() / (1024.0 * 1024.0)
              << " MB, " << TOTAL_PALABRAS << " palabras).\n";
    return 0;
}
