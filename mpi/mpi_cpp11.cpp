// =====================================================================
//  Trabajo final - Problema 1: Contador de palabras
//  Version MPI (memoria distribuida, un proceso por equipo/nodo)
//  VARIANTE C++11: para equipos con g++ antiguo (menor a 7), p. ej. VMs de 32 bits
//
//  Compilar:  mpicxx -O2 -std=c++11 mpi_cpp11.cpp -o mpi
//  Ejecutar en 4 equipos, 1 proceso por nodo:
//      OpenMPI: mpirun --hostfile hosts.txt -np 4 --map-by node ./mpi palabras.txt
//      MPICH:   mpiexec -f hosts.txt -n 4 -ppn 1 ./mpi palabras.txt
//  Opcion --solo-red: el proceso 0 (maestro) SOLO reparte y junta;
//      todo el conteo lo hacen los demas nodos a traves de la red.
//      mpirun --hostfile hosts.txt -np 5 --map-by node ./mpi palabras.txt --solo-red
//
//  Flujo:
//   1) El proceso 0 lee el archivo a un arreglo                 (NO se mide)
//   2) El proceso 0 corta el texto en bloques sin partir palabras
//      y los envia por la red a cada nodo (MPI_Scatterv)        (SI se mide)
//   3) Cada nodo cuenta las palabras de su bloque               (SI se mide)
//   4) Cada nodo envia su tabla al proceso 0 (MPI_Gatherv) y
//      el proceso 0 las combina                                 (SI se mide)
//   5) El proceso 0 muestra los resultados                      (NO se mide)
// =====================================================================
#include <mpi.h>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <string>
#include <unordered_map>
#include <map>
#include <cstring>

static inline bool es_espacio(char c) {
    return c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '\v' || c == '\f';
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int rango, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rango);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    const char* ruta = "palabras.txt";
    bool maestro_procesa = true;
    for (int a = 1; a < argc; ++a) {
        if (std::strcmp(argv[a], "--solo-red") == 0) maestro_procesa = false;
        else ruta = argv[a];
    }
    if (nprocs == 1) maestro_procesa = true;   // con un solo proceso no hay a quien repartir
    int trabajadores = maestro_procesa ? nprocs : nprocs - 1;

    // Nombre del equipo donde corre cada proceso (evidencia de que es en red)
    char nombre[MPI_MAX_PROCESSOR_NAME] = {0};
    int largo = 0;
    MPI_Get_processor_name(nombre, &largo);
    std::vector<char> nombres;
    if (rango == 0) nombres.resize((size_t)nprocs * MPI_MAX_PROCESSOR_NAME);
    MPI_Gather(nombre, MPI_MAX_PROCESSOR_NAME, MPI_CHAR,
               nombres.data(), MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);

    // ---------------- 1. LECTURA (solo proceso 0, no se mide) -------------
    std::vector<char> texto;
    long long n = 0;
    if (rango == 0) {
        std::cout << "Procesos MPI: " << nprocs << "\n";
        for (int r = 0; r < nprocs; ++r)
            std::cout << "  Proceso " << r << " en el equipo: "
                      << &nombres[(size_t)r * MPI_MAX_PROCESSOR_NAME] << "\n";
        std::cout << "Modo: " << (maestro_procesa ? "todos los procesos cuentan"
                                                  : "--solo-red (el maestro solo reparte y junta)")
                  << "\n";
        std::cout << "Leyendo " << ruta << " en el proceso 0...\n";
        std::ifstream archivo(ruta, std::ios::binary);
        if (!archivo.is_open()) {
            std::cout << "Error: no se pudo abrir " << ruta << "\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        archivo.seekg(0, std::ios::end);
        n = (long long)archivo.tellg();
        archivo.seekg(0, std::ios::beg);
        texto.resize(n);
        archivo.read(texto.data(), n);
        archivo.close();
        std::cout << "Caracteres cargados en el arreglo: " << n << "\n";
    }

    // ---------------- 2. PROCESAMIENTO (SI se mide) -----------------------
    MPI_Barrier(MPI_COMM_WORLD);
    double t_inicio = MPI_Wtime();

    // 2a. El proceso 0 calcula los bloques, cortando siempre en un separador
    std::vector<int> cuentas(nprocs, 0), desplaz(nprocs, 0);
    if (rango == 0) {
        std::vector<long long> limite(trabajadores + 1);
        limite[0] = 0;
        limite[trabajadores] = n;
        for (int k = 1; k < trabajadores; ++k) {
            long long b = n * k / trabajadores;
            if (b < limite[k - 1]) b = limite[k - 1];
            while (b < n && !es_espacio(texto[b])) ++b;   // no partir palabras
            limite[k] = b;
        }
        for (int k = 0; k < trabajadores; ++k) {
            int r = maestro_procesa ? k : k + 1;
            cuentas[r] = (int)(limite[k + 1] - limite[k]);
            desplaz[r] = (int)limite[k];
        }
    }

    // 2b. Envio de los bloques por la red
    int mi_cuenta = 0;
    MPI_Scatter(cuentas.data(), 1, MPI_INT, &mi_cuenta, 1, MPI_INT, 0, MPI_COMM_WORLD);
    std::vector<char> bloque(mi_cuenta > 0 ? mi_cuenta : 1);
    MPI_Scatterv(texto.data(), cuentas.data(), desplaz.data(), MPI_CHAR,
                 bloque.data(), mi_cuenta, MPI_CHAR, 0, MPI_COMM_WORLD);

    // 2c. Conteo local en cada nodo
    double tc_inicio = MPI_Wtime();
    std::unordered_map<std::string, long long> local;
    long long mis_palabras = 0;
    long long i = 0;
    while (i < mi_cuenta) {
        while (i < mi_cuenta && es_espacio(bloque[i])) ++i;
        long long a = i;
        while (i < mi_cuenta && !es_espacio(bloque[i])) ++i;
        if (i > a) {
            local[std::string(bloque.data() + a, i - a)]++;
            ++mis_palabras;
        }
    }
    double t_computo = MPI_Wtime() - tc_inicio;

    // 2d. Empaquetar la tabla local: palabras separadas por '\0' + conteos
    std::string claves;
    std::vector<long long> valores;
    for (const auto& par : local) {
        claves.append(par.first.data(), par.first.size());
        claves.push_back('\0');
        valores.push_back(par.second);
    }
    int tam_claves = (int)claves.size();
    int num_valores = (int)valores.size();

    // 2e. Recolectar todas las tablas en el proceso 0
    std::vector<int> tams(nprocs), nums(nprocs), desp_c(nprocs), desp_v(nprocs);
    MPI_Gather(&tam_claves, 1, MPI_INT, tams.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gather(&num_valores, 1, MPI_INT, nums.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<char> todas_claves;
    std::vector<long long> todos_valores;
    if (rango == 0) {
        int tc = 0, tv = 0;
        for (int r = 0; r < nprocs; ++r) {
            desp_c[r] = tc; tc += tams[r];
            desp_v[r] = tv; tv += nums[r];
        }
        todas_claves.resize(tc > 0 ? tc : 1);
        todos_valores.resize(tv > 0 ? tv : 1);
    }
    MPI_Gatherv(claves.data(), tam_claves, MPI_CHAR,
                todas_claves.data(), tams.data(), desp_c.data(), MPI_CHAR, 0, MPI_COMM_WORLD);
    MPI_Gatherv(valores.data(), num_valores, MPI_LONG_LONG,
                todos_valores.data(), nums.data(), desp_v.data(), MPI_LONG_LONG, 0, MPI_COMM_WORLD);

    // 2f. El proceso 0 combina las tablas de todos los nodos
    std::unordered_map<std::string, long long> conteo;
    if (rango == 0) {
        for (int r = 0; r < nprocs; ++r) {
            const char* p = todas_claves.data() + desp_c[r];
            for (int k = 0; k < nums[r]; ++k) {
                std::string palabra(p);
                conteo[palabra] += todos_valores[desp_v[r] + k];
                p += palabra.size() + 1;
            }
        }
    }

    double t_fin = MPI_Wtime();
    double tiempo = t_fin - t_inicio;

    // Datos por nodo para mostrarlos (no se mide)
    std::vector<long long> palabras_nodo(nprocs);
    std::vector<double> computo_nodo(nprocs);
    MPI_Gather(&mis_palabras, 1, MPI_LONG_LONG, palabras_nodo.data(), 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
    MPI_Gather(&t_computo, 1, MPI_DOUBLE, computo_nodo.data(), 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // ---------------- 3. RESULTADOS (solo proceso 0, no se mide) ----------
    if (rango == 0) {
        std::map<std::string, long long> ordenado(conteo.begin(), conteo.end());
        long long total = 0;

        std::ofstream res("resultados_mpi.txt");
        std::cout << "\n============= FRECUENCIA DE PALABRAS (MPI) ==============\n";
        for (const auto& par : ordenado) {
            std::cout << std::left << std::setw(20) << par.first << " : " << par.second << "\n";
            res << par.first << " " << par.second << "\n";
            total += par.second;
        }
        res.close();

        double max_computo = 0;
        std::cout << "---------------------------------------------------------\n";
        std::cout << std::fixed << std::setprecision(6);
        for (int r = 0; r < nprocs; ++r) {
            std::cout << "Proceso " << r << " (" << &nombres[(size_t)r * MPI_MAX_PROCESSOR_NAME]
                      << "): " << palabras_nodo[r] << " palabras, computo " << computo_nodo[r] << " s\n";
            if (computo_nodo[r] > max_computo) max_computo = computo_nodo[r];
        }
        std::cout << "Total de palabras:      " << total << "\n";
        std::cout << "Palabras distintas:     " << ordenado.size() << "\n";
        std::cout << "Resultados guardados en resultados_mpi.txt\n";
        std::cout << "\nComputo (nodo mas lento):        " << max_computo << " s\n";
        std::cout << "Comunicacion por red y combinado: " << (tiempo - max_computo) << " s (aprox.)\n";
        std::cout << "\n>>> TIEMPO DE PROCESAMIENTO MPI (" << nprocs << " procesos): " << tiempo
                  << " s (" << std::setprecision(3) << tiempo * 1000.0 << " ms)\n";
    }

    MPI_Finalize();
    return 0;
}
