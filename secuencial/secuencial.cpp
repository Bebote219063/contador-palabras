// =====================================================================
//  Trabajo final - Problema 1: Contador de palabras
//  Version SECUENCIAL
//
//  Compilar:  g++ -O2 -std=c++17 secuencial.cpp -o secuencial
//  Uso:       ./secuencial [palabras.txt]
//
//  1) Lee el archivo completo a un arreglo de caracteres   (NO se mide)
//  2) Identifica cada palabra y cuenta su frecuencia        (SI se mide)
//  3) Muestra/guarda cada palabra con su frecuencia         (NO se mide)
// =====================================================================
#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <string>
#include <string_view>
#include <unordered_map>
#include <map>
#include <chrono>

// Separadores de palabras: espacio, salto de linea, tabulador, etc.
static inline bool es_espacio(char c) {
    return c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '\v' || c == '\f';
}

int main(int argc, char* argv[]) {
    const char* ruta = (argc > 1) ? argv[1] : "palabras.txt";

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

    // ---------------- 2. PROCESAMIENTO (SI se mide) -----------------------
    auto t_inicio = std::chrono::steady_clock::now();

    std::unordered_map<std::string_view, long long> conteo;
    long long i = 0;
    while (i < n) {
        while (i < n && es_espacio(texto[i])) ++i;        // saltar separadores
        long long ini = i;
        while (i < n && !es_espacio(texto[i])) ++i;       // recorrer la palabra
        if (i > ini) conteo[std::string_view(texto.data() + ini, i - ini)]++;
    }

    auto t_fin = std::chrono::steady_clock::now();
    double tiempo = std::chrono::duration<double>(t_fin - t_inicio).count();

    // ---------------- 3. RESULTADOS (no se mide) --------------------------
    std::map<std::string, long long> ordenado;            // orden alfabetico
    long long total = 0;
    for (const auto& par : conteo) {
        ordenado[std::string(par.first)] += par.second;
        total += par.second;
    }

    std::ofstream res("resultados_secuencial.txt");
    std::cout << "\n========== FRECUENCIA DE PALABRAS (SECUENCIAL) ==========\n";
    for (const auto& par : ordenado) {
        std::cout << std::left << std::setw(20) << par.first << " : " << par.second << "\n";
        res << par.first << " " << par.second << "\n";
    }
    res.close();

    std::cout << "---------------------------------------------------------\n";
    std::cout << "Total de palabras:      " << total << "\n";
    std::cout << "Palabras distintas:     " << ordenado.size() << "\n";
    std::cout << "Resultados guardados en resultados_secuencial.txt\n";
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "\n>>> TIEMPO DE PROCESAMIENTO SECUENCIAL: " << tiempo << " s ("
              << std::setprecision(3) << tiempo * 1000.0 << " ms)\n";
    return 0;
}
