// =====================================================================
//  Trabajo final - Problema 1: Contador de palabras
//  Version CUDA (GPU)
//
//  Compilar:  nvcc -O3 cuda.cu -o cuda
//             (si sale "no kernel image is available", agrega la
//              arquitectura de tu GPU, p. ej. -arch=sm_75 para T4/RTX 20xx,
//              -arch=sm_86 para RTX 30xx, -arch=sm_89 para RTX 40xx)
//  Uso:       ./cuda [palabras.txt]
//
//  Idea:
//   - Cada hilo de la GPU revisa una posicion del texto. Si ahi EMPIEZA
//     una palabra, calcula su hash (FNV-1a de 64 bits) y la cuenta.
//   - Cada bloque cuenta primero en una tabla hash en memoria compartida
//     (rapida) y al final vacia su tabla a una tabla hash global con
//     operaciones atomicas (atomicCAS / atomicAdd).
//   - Para cada palabra distinta se guarda la posicion de una aparicion;
//     con eso la CPU recupera el texto de la palabra para mostrarla.
// =====================================================================
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <string>
#include <unordered_map>
#include <map>
#include <chrono>
#include <cuda_runtime.h>

#define CHECK(llamada)                                                        \
    do {                                                                      \
        cudaError_t e_ = (llamada);                                           \
        if (e_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "Error CUDA en %s:%d: %s\n", __FILE__,       \
                         __LINE__, cudaGetErrorString(e_));                   \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

typedef unsigned long long ull;

#define VACIO            0ULL          // marca de ranura libre en las tablas
#define TAM_GLOBAL       (1u << 20)    // ranuras de la tabla global (hasta ~1M palabras distintas)
#define TAM_LOCAL        1024          // ranuras de la tabla en memoria compartida (por bloque)
#define MAX_SONDEO_LOCAL 64            // intentos en la tabla local antes de ir a la global

__host__ __device__ inline bool es_espacio(char c) {
    return c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '\v' || c == '\f';
}

// Inserta (clave, cantidad) en la tabla hash global con sondeo lineal
__device__ void insertar_global(ull* g_claves, ull* g_conteos, long long* g_pos,
                                ull clave, ull cantidad, long long pos, int* desborde) {
    unsigned int idx = (unsigned int)(clave & (TAM_GLOBAL - 1));
    for (unsigned int intento = 0; intento < TAM_GLOBAL; ++intento) {
        ull previo = atomicCAS(&g_claves[idx], VACIO, clave);
        if (previo == VACIO) {                 // ranura nueva: guardo donde esta la palabra
            g_pos[idx] = pos;
            atomicAdd(&g_conteos[idx], cantidad);
            return;
        }
        if (previo == clave) {                 // la palabra ya estaba
            atomicAdd(&g_conteos[idx], cantidad);
            return;
        }
        idx = (idx + 1) & (TAM_GLOBAL - 1);    // ocupada por otra: siguiente ranura
    }
    atomicExch(desborde, 1);                   // tabla llena (demasiadas palabras distintas)
}

// Kernel principal: identifica palabras y las cuenta
__global__ void contar_palabras(const char* texto, long long n,
                                ull* g_claves, ull* g_conteos, long long* g_pos,
                                int* desborde) {
    __shared__ ull          s_claves[TAM_LOCAL];
    __shared__ unsigned int s_conteos[TAM_LOCAL];
    __shared__ long long    s_pos[TAM_LOCAL];

    for (int k = threadIdx.x; k < TAM_LOCAL; k += blockDim.x) {
        s_claves[k] = VACIO;
        s_conteos[k] = 0;
    }
    __syncthreads();

    long long paso = (long long)blockDim.x * gridDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += paso) {
        // ¿Empieza una palabra en la posicion i?
        if (es_espacio(texto[i])) continue;
        if (i > 0 && !es_espacio(texto[i - 1])) continue;

        // Hash FNV-1a de la palabra completa
        ull h = 14695981039346656037ULL;
        long long j = i;
        while (j < n && !es_espacio(texto[j])) {
            h ^= (unsigned char)texto[j];
            h *= 1099511628211ULL;
            ++j;
        }
        if (h == VACIO) h = 1;

        // Contar en la tabla de memoria compartida del bloque
        unsigned int idx = (unsigned int)(h & (TAM_LOCAL - 1));
        bool contado = false;
        for (int s = 0; s < MAX_SONDEO_LOCAL; ++s) {
            ull previo = atomicCAS(&s_claves[idx], VACIO, h);
            if (previo == VACIO) { s_pos[idx] = i; atomicAdd(&s_conteos[idx], 1u); contado = true; break; }
            if (previo == h)     {                 atomicAdd(&s_conteos[idx], 1u); contado = true; break; }
            idx = (idx + 1) & (TAM_LOCAL - 1);
        }
        // Si la tabla local esta llena, se cuenta directo en la global
        if (!contado) insertar_global(g_claves, g_conteos, g_pos, h, 1ULL, i, desborde);
    }
    __syncthreads();

    // Vaciar la tabla local del bloque en la tabla global
    for (int k = threadIdx.x; k < TAM_LOCAL; k += blockDim.x) {
        if (s_claves[k] != VACIO)
            insertar_global(g_claves, g_conteos, g_pos, s_claves[k], (ull)s_conteos[k], s_pos[k], desborde);
    }
}

// Junta las ranuras ocupadas de la tabla global en un arreglo compacto
__global__ void compactar(const ull* g_claves, const ull* g_conteos, const long long* g_pos,
                          ull* out_conteos, long long* out_pos, unsigned int* total) {
    unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < TAM_GLOBAL && g_claves[k] != VACIO) {
        unsigned int j = atomicAdd(total, 1u);
        out_conteos[j] = g_conteos[k];
        out_pos[j] = g_pos[k];
    }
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
    if (n <= 0) { std::cout << "Error: archivo vacio\n"; return 1; }
    std::vector<char> texto(n);
    archivo.read(texto.data(), n);
    archivo.close();
    std::cout << "Caracteres cargados en el arreglo: " << n << "\n";

    // Informacion de la GPU
    int dispositivo = 0;
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, dispositivo));
    std::cout << "GPU: " << prop.name << " | SMs: " << prop.multiProcessorCount
              << " | Memoria: " << prop.totalGlobalMem / (1024 * 1024) << " MB"
              << " | Compute capability: " << prop.major << "." << prop.minor << "\n";

    // Preparacion de la GPU (no se mide): crear contexto y reservar memoria
    CHECK(cudaFree(0));
    char* d_texto;
    ull *d_claves, *d_conteos, *d_out_conteos;
    long long *d_pos, *d_out_pos;
    unsigned int* d_total;
    int* d_desborde;
    CHECK(cudaMalloc(&d_texto, n));
    CHECK(cudaMalloc(&d_claves, TAM_GLOBAL * sizeof(ull)));
    CHECK(cudaMalloc(&d_conteos, TAM_GLOBAL * sizeof(ull)));
    CHECK(cudaMalloc(&d_pos, TAM_GLOBAL * sizeof(long long)));
    CHECK(cudaMalloc(&d_out_conteos, TAM_GLOBAL * sizeof(ull)));
    CHECK(cudaMalloc(&d_out_pos, TAM_GLOBAL * sizeof(long long)));
    CHECK(cudaMalloc(&d_total, sizeof(unsigned int)));
    CHECK(cudaMalloc(&d_desborde, sizeof(int)));

    const int hilos = 256;
    const int bloques = prop.multiProcessorCount * 8;
    std::cout << "Configuracion: " << bloques << " bloques x " << hilos << " hilos = "
              << (long long)bloques * hilos << " hilos de GPU\n";

    cudaEvent_t k_ini, k_fin;
    CHECK(cudaEventCreate(&k_ini));
    CHECK(cudaEventCreate(&k_fin));

    // ---------------- 2. PROCESAMIENTO (SI se mide) -----------------------
    auto t_inicio = std::chrono::steady_clock::now();

    // 2a. Copiar el texto a la GPU y limpiar las tablas
    CHECK(cudaMemcpy(d_texto, texto.data(), n, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(d_claves, 0, TAM_GLOBAL * sizeof(ull)));
    CHECK(cudaMemset(d_conteos, 0, TAM_GLOBAL * sizeof(ull)));
    CHECK(cudaMemset(d_total, 0, sizeof(unsigned int)));
    CHECK(cudaMemset(d_desborde, 0, sizeof(int)));

    // 2b. Kernels: conteo y compactacion
    CHECK(cudaEventRecord(k_ini));
    contar_palabras<<<bloques, hilos>>>(d_texto, n, d_claves, d_conteos, d_pos, d_desborde);
    compactar<<<(TAM_GLOBAL + 255) / 256, 256>>>(d_claves, d_conteos, d_pos,
                                                 d_out_conteos, d_out_pos, d_total);
    CHECK(cudaEventRecord(k_fin));
    CHECK(cudaGetLastError());

    // 2c. Traer los resultados de la GPU
    unsigned int distintas = 0;
    int desborde = 0;
    CHECK(cudaMemcpy(&distintas, d_total, sizeof(unsigned int), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&desborde, d_desborde, sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<ull> h_conteos(distintas);
    std::vector<long long> h_pos(distintas);
    if (distintas > 0) {
        CHECK(cudaMemcpy(h_conteos.data(), d_out_conteos, distintas * sizeof(ull), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(h_pos.data(), d_out_pos, distintas * sizeof(long long), cudaMemcpyDeviceToHost));
    }

    // 2d. Recuperar el texto de cada palabra a partir de su posicion
    std::unordered_map<std::string, long long> conteo;
    for (unsigned int k = 0; k < distintas; ++k) {
        long long p = h_pos[k], q = p;
        while (q < n && !es_espacio(texto[q])) ++q;
        conteo[std::string(texto.data() + p, q - p)] += (long long)h_conteos[k];
    }

    auto t_fin = std::chrono::steady_clock::now();
    double tiempo = std::chrono::duration<double>(t_fin - t_inicio).count();
    float ms_kernel = 0;
    CHECK(cudaEventElapsedTime(&ms_kernel, k_ini, k_fin));

    if (desborde) std::cout << "AVISO: la tabla global se lleno; hay demasiadas palabras distintas.\n";

    // ---------------- 3. RESULTADOS (no se mide) --------------------------
    std::map<std::string, long long> ordenado(conteo.begin(), conteo.end());
    long long total = 0;

    std::ofstream res("resultados_cuda.txt");
    std::cout << "\n============ FRECUENCIA DE PALABRAS (CUDA) ==============\n";
    for (const auto& par : ordenado) {
        std::cout << std::left << std::setw(20) << par.first << " : " << par.second << "\n";
        res << par.first << " " << par.second << "\n";
        total += par.second;
    }
    res.close();

    std::cout << "---------------------------------------------------------\n";
    std::cout << "Total de palabras:      " << total << "\n";
    std::cout << "Palabras distintas:     " << ordenado.size() << "\n";
    std::cout << "Resultados guardados en resultados_cuda.txt\n";
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "\nTiempo solo de kernels en GPU:   " << ms_kernel / 1000.0 << " s ("
              << std::setprecision(3) << ms_kernel << " ms)\n";
    std::cout << std::setprecision(6);
    std::cout << "\n>>> TIEMPO DE PROCESAMIENTO CUDA (incluye copias CPU<->GPU): " << tiempo
              << " s (" << std::setprecision(3) << tiempo * 1000.0 << " ms)\n";

    cudaFree(d_texto); cudaFree(d_claves); cudaFree(d_conteos); cudaFree(d_pos);
    cudaFree(d_out_conteos); cudaFree(d_out_pos); cudaFree(d_total); cudaFree(d_desborde);
    cudaEventDestroy(k_ini); cudaEventDestroy(k_fin);
    return 0;
}
