// =====================================================================
//  Trabajo final - Problema 1: Contador de palabras
//  Version OpenMP (memoria compartida, varios hilos)
//
//  Compilar:  g++ -O2 -std=c++17 -fopenmp openmp.cpp -o openmp
//  Uso:       ./openmp [palabras.txt] [num_hilos]
//             Si no se da num_hilos se usa un hilo por nucleo
//             (omp_get_num_procs), con un minimo de 4 hilos.
//
//  Idea: el arreglo de texto se divide en tantos bloques como hilos.
//  Cada hilo cuenta las palabras de su bloque en su propia tabla
//  (sin competir con los demas) y al final las tablas se combinan.
// =====================================================================
#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <string>
#include <string_view>
#include <unordered_map>
#include <map>
#include <cstdlib>
#include <omp.h>

static inline bool es_espacio(char c) {
    return c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '\v' || c == '\f';
}

int main(int argc, char* argv[]) {
    const char* ruta = (argc > 1) ? argv[1] : "palabras.txt";
    int nucleos = omp_get_num_procs();
    int hilos = (argc > 2) ? std::atoi(argv[2]) : nucleos;
    if (hilos < 4) hilos = 4;                 // requisito: al menos 4 hilos

    // ---------------- 1. LECTURA DEL ARCHIVO A UN ARREGLO (no se mide) ----
    std::cout << "Leyendo " << ruta << "...\n";
    std::ifstream archivo(ruta, std::ios::binary);
    if (!archivo.is_open()) {
        std::cout << "Error: no se pudo abrir " << ruta << "\n";
        return 1;
    }
    archivo.seekg(0, std::ios::end);
    long long n = (long long)archivo.tellg();
    archivo.seekg(0, std::ios::beg);
    std::vector<char> texto(n);
    archivo.read(texto.data(), n);
    archivo.close();
    std::cout << "Caracteres cargados en el arreglo: " << n << "\n";
    std::cout << "Procesadores logicos detectados:   " << nucleos << "\n";
    std::cout << "Hilos OpenMP a utilizar:           " << hilos << "\n";

    std::unordered_map<std::string_view, long long> conteo;   // resultado global
    std::vector<long long> palabras_por_hilo(hilos, 0);

    // ---------------- 2. PROCESAMIENTO (SI se mide) -----------------------
    double t_inicio = omp_get_wtime();

    #pragma omp parallel num_threads(hilos)
    {
        int id = omp_get_thread_num();
        int nt = omp_get_num_threads();

        // Bloque del arreglo que le toca a este hilo
        long long ini = n * id / nt;
        long long fin = n * (id + 1) / nt;

        // Si el bloque empieza a media palabra, esa palabra le pertenece
        // al hilo anterior: se salta hasta el inicio de la siguiente.
        while (ini > 0 && ini < n && !es_espacio(texto[ini - 1])) ++ini;

        // Tabla local del hilo (no hay competencia entre hilos)
        std::unordered_map<std::string_view, long long> local;
        long long mis_palabras = 0;
        long long i = ini;
        while (i < fin) {
            while (i < fin && es_espacio(texto[i])) ++i;
            if (i >= fin) break;
            long long a = i;
            // Una palabra que empieza en mi bloque se termina de leer
            // aunque cruce el limite 'fin'
            while (i < n && !es_espacio(texto[i])) ++i;
            local[std::string_view(texto.data() + a, i - a)]++;
            ++mis_palabras;
        }
        palabras_por_hilo[id] = mis_palabras;

        // Combinar la tabla local con la global (un hilo a la vez)
        #pragma omp critical
        {
            for (const auto& par : local) conteo[par.first] += par.second;
        }
    }

    double t_fin = omp_get_wtime();
    double tiempo = t_fin - t_inicio;

    // ---------------- 3. RESULTADOS (no se mide) --------------------------
    std::map<std::string, long long> ordenado;
    long long total = 0;
    for (const auto& par : conteo) {
        ordenado[std::string(par.first)] += par.second;
        total += par.second;
    }

    std::ofstream res("resultados_openmp.txt");
    std::cout << "\n=========== FRECUENCIA DE PALABRAS (OpenMP) =============\n";
    for (const auto& par : ordenado) {
        std::cout << std::left << std::setw(20) << par.first << " : " << par.second << "\n";
        res << par.first << " " << par.second << "\n";
    }
    res.close();

    std::cout << "---------------------------------------------------------\n";
    for (int h = 0; h < hilos; ++h)
        std::cout << "Hilo " << h << " proceso " << palabras_por_hilo[h] << " palabras\n";
    std::cout << "Total de palabras:      " << total << "\n";
    std::cout << "Palabras distintas:     " << ordenado.size() << "\n";
    std::cout << "Resultados guardados en resultados_openmp.txt\n";
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "\n>>> TIEMPO DE PROCESAMIENTO OpenMP (" << hilos << " hilos): " << tiempo
              << " s (" << std::setprecision(3) << tiempo * 1000.0 << " ms)\n";
    return 0;
}
