# Trabajo final: Programación paralela. Problema 1: Contador de palabras

Implementación del contador de palabras en cuatro modalidades: **Secuencial, OpenMP, MPI y CUDA**.
Las cuatro leen el mismo archivo `palabras.txt` (10,500,000 palabras), cuentan cuántas veces aparece cada palabra y muestran el resultado ordenado alfabéticamente.

## Estructura

```
generador/generador.cpp   Genera palabras.txt en paralelo (OpenMP)
secuencial/secuencial.cpp Versión secuencial
openmp/openmp.cpp         Versión OpenMP (un hilo por núcleo, mínimo 4)
mpi/mpi.cpp               Versión MPI (un proceso por equipo, reparto por red)
mpi/hosts.txt             Archivo de nodos usado (IPs de las 4 VMs)
mpi/correr.sh             Script que lanza MPI en los 4 nodos
mpi/mpi_cpp11.cpp         Variante MPI para compiladores viejos (C++11)
cuda/cuda.cu              Versión CUDA (GPU)
cuda/colab_cuda.ipynb     Cuaderno para correr la versión CUDA en Google Colab
Makefile                  Compila todo en Linux
```

## Qué se mide en las cuatro versiones

Todas siguen los mismos tres pasos:

1. **Lectura** del archivo completo a un arreglo de caracteres. *No se mide.*
2. **Procesamiento**: identificar cada palabra (separada por espacios o saltos de línea) y contar su frecuencia. *Sí se mide.*
3. **Impresión** de cada palabra con su frecuencia y del tiempo. *No se mide.*

| Modalidad | Cómo se reparte el trabajo | Qué incluye el tiempo |
|---|---|---|
| Secuencial | Un solo hilo recorre todo el arreglo | Identificar y contar |
| OpenMP | El arreglo se divide en N bloques, uno por hilo; cada hilo cuenta en su tabla y al final se combinan (`critical`) | Conteo paralelo + combinación |
| MPI | El proceso 0 corta el texto sin partir palabras y lo envía por red (`MPI_Scatterv`); cada nodo cuenta su bloque; las tablas regresan al proceso 0 (`MPI_Gatherv`) y se combinan | Envío por red + conteo + recolección + combinación |
| CUDA | Cada hilo de la GPU revisa una posición; si ahí empieza una palabra calcula su hash y la cuenta en una tabla en memoria compartida; luego se combinan en una tabla global con atómicas | Copia CPU→GPU + kernels + copia GPU→CPU |

Cada programa guarda su resultado en `resultados_<modalidad>.txt`. Si los archivos son idénticos, las versiones dieron resultados equivalentes (`make comparar`, `diff` en Linux o `fc` en Windows).

---

## Paso 0: generar los datos (una sola vez)

```bash
g++ -O2 -fopenmp generador/generador.cpp -o generador_bin
./generador_bin palabras.txt 10500000
```

Cada palabra depende solo de su posición, no del número de hilos. Por eso el archivo sale **idéntico en cualquier computadora**.
Para comprobarlo: `md5sum palabras.txt` (Linux) o `certutil -hashfile palabras.txt MD5` (Windows) debe dar
`7ce09d220641786fe974def545ea5725`.

Copien `palabras.txt` a la carpeta donde ejecuten cada versión.

## 1. Secuencial

```bash
g++ -O2 -std=c++17 secuencial/secuencial.cpp -o secuencial_bin
./secuencial_bin palabras.txt
```

## 2. OpenMP

```bash
g++ -O2 -std=c++17 -fopenmp openmp/openmp.cpp -o openmp_bin
./openmp_bin palabras.txt          # un hilo por procesador lógico (mínimo 4)
./openmp_bin palabras.txt 8        # o indicar el número de hilos
```

`omp_get_num_procs()` cuenta procesadores **lógicos**. Si su CPU tiene *hyper-threading* (por ejemplo, 4 núcleos y 8 hilos), para "un hilo por núcleo" pasen el número de núcleos físicos: `./openmp_bin palabras.txt 4`.

**Windows (Visual Studio):** proyecto de consola → Propiedades → C/C++ → Lenguaje → *Compatibilidad con OpenMP: Sí* y *Estándar de C++: ISO C++17*. Compilen en **Release**, no en Debug.

## 3. MPI en 4 equipos (un proceso por nodo, todo por red)

El proceso 0 es el único que lee `palabras.txt`. Los demás nodos reciben su parte **por la red**.

### Configuración usada en la entrega: 4 máquinas virtuales en VirtualBox

- **Nodos:** 4 VMs con Ubuntu 26.04 LTS (`nodo1` a `nodo4`), con 2 vCPU y 1.5 GB de RAM cada una. `nodo2`, `nodo3` y `nodo4` son clones enlazados de `nodo1`, con MAC nuevas.
- **Red:** adaptador *Host-only* de VirtualBox (`192.168.56.0/24`). Primero se probó en modo puente por Wi-Fi, pero la conexión se cortaba con el tráfico de MPI.
- **MPI:** OpenMPI 5 (paquete `openmpi-bin`). Se usan `mpicxx.openmpi` y `mpirun.openmpi` para no mezclarlo con MPICH.
- **SSH sin contraseña:** la llave de `nodo1` se creó y se autorizó antes de clonar, así que los 4 nodos confían entre sí.

En `nodo1`, dentro de `~/mpi` (con `mpi.cpp`, `palabras.txt`, `hosts.txt` y `correr.sh`):

```bash
mpicxx.openmpi -O2 -std=c++17 mpi.cpp -o mpi    # compilar ANTES de clonar, o copiar el ejecutable a cada nodo
./correr.sh                                     # muestra el nombre de cada nodo y lanza mpirun con 4 procesos
```

`correr.sh` ejecuta:
`mpirun.openmpi --hostfile hosts.txt -np 4 --map-by node --mca btl_tcp_if_include enp0s3 --prtemca oob_tcp_if_include enp0s3 ./mpi palabras.txt`

### Opción con equipos físicos: Linux (Ubuntu) + OpenMPI

En **los 4 equipos** (misma red Wi-Fi o switch, mismo nombre de usuario):

```bash
sudo apt update
sudo apt install -y openmpi-bin libopenmpi-dev openssh-server g++
hostname -I        # anoten la IP de cada equipo
mkdir -p ~/mpi
```

Solo en el **equipo maestro**:

```bash
# 1) SSH sin contraseña hacia todos los equipos (incluido él mismo)
ssh-keygen -t ed25519          # Enter a todo
ssh-copy-id usuario@192.168.1.10
ssh-copy-id usuario@192.168.1.11
ssh-copy-id usuario@192.168.1.12
ssh-copy-id usuario@192.168.1.13

# 2) Compilar y copiar el ejecutable a la MISMA ruta en todos
cd ~/mpi
mpicxx -O2 -std=c++17 mpi.cpp -o mpi
for ip in 192.168.1.11 192.168.1.12 192.168.1.13; do scp mpi usuario@$ip:~/mpi/; done

# 3) hosts.txt con las IP reales (una por línea):  192.168.1.10 slots=1
# 4) Ejecutar: 4 procesos, uno por nodo
mpirun --hostfile hosts.txt -np 4 --map-by node ./mpi palabras.txt
```

Al inicio, el programa imprime **en qué equipo corre cada proceso**. Esa salida es la evidencia de que el trabajo se hizo en red, así que muéstrenla en el video.

Problemas comunes:
- **Se queda colgado o hay error de conexión:** desactiven el firewall durante la prueba (`sudo ufw disable`). Si hay varias interfaces de red, agreguen `--mca btl_tcp_if_include 192.168.1.0/24` (con su subred).
- **Aparece "Procesos MPI: 1" cuatro veces:** el `mpirun` no corresponde a la biblioteca con la que compilaron. Usen OpenMPI tanto para compilar como para ejecutar. Con el paquete MPICH de Ubuntu 24.04 pasa esto.
- **Todos los equipos deben tener la misma versión de Ubuntu y de OpenMPI.** Si no, compilen `mpi.cpp` en cada uno.

Con **MPICH** en lugar de OpenMPI, `hosts.txt` lleva solo las IP y se ejecuta así:
`mpiexec -f hosts.txt -n 4 -ppn 1 ./mpi palabras.txt`

**Si el profesor pide que el maestro no procese nada ("0 % local"):** usen 5 equipos y la opción `--solo-red`. Con ella, el proceso 0 solo reparte y junta, y los otros 4 nodos cuentan:
`mpirun --hostfile hosts.txt -np 5 --map-by node ./mpi palabras.txt --solo-red`

### Opción Windows: MS-MPI

1. En los 4 equipos instalen **MS-MPI** (`msmpisetup.exe`). En el maestro instalen también el SDK (`msmpisdk.msi`).
2. Compilen en *Developer Command Prompt for VS*:
   `cl /EHsc /O2 /std:c++17 /I"%MSMPI_INC%" mpi.cpp /link /LIBPATH:"%MSMPI_LIB64%" msmpi.lib`
3. Copien `mpi.exe` a `C:\mpi\` en los 4 equipos. `palabras.txt` va solo en el maestro.
4. En cada equipo, en una consola como administrador: `smpd -d`
5. En el maestro:
   `mpiexec -hosts 4 IP1 1 IP2 1 IP3 1 IP4 1 -wdir C:\mpi C:\mpi\mpi.exe palabras.txt`
   Todos los equipos deben tener el mismo usuario y contraseña, y el firewall debe permitir `smpd.exe` y `mpi.exe`.

## 4. CUDA

**Con GPU NVIDIA propia** (CUDA Toolkit instalado):

```bash
nvcc -O3 cuda/cuda.cu -o cuda_bin
./cuda_bin palabras.txt
```

Si sale *"no kernel image is available"*, agreguen la arquitectura de su GPU: `-arch=sm_75` (GTX 16xx, RTX 20xx, T4), `-arch=sm_86` (RTX 30xx) o `-arch=sm_89` (RTX 40xx).

**Sin GPU NVIDIA:** abran `cuda/colab_cuda.ipynb` en Google Colab, elijan *Entorno de ejecución → GPU (T4)* y ejecuten las celdas. El cuaderno genera el mismo `palabras.txt` (verificado con MD5) y también corre la versión secuencial en esa misma máquina, para calcular el speedup de CUDA con la misma base.

El programa muestra dos tiempos:
- **Tiempo de procesamiento CUDA:** incluye las copias CPU↔GPU. Es el que va en la tabla comparativa.
- **Tiempo solo de kernels:** sirve para el análisis, porque muestra cuánto pesa la transferencia de datos.

---

## Guion sugerido para cada video (máximo 5 minutos)

Antes de grabar: pantalla completa, reloj del sistema visible, letra grande (terminal y editor a 18–20 pt o más).

1. **(0:00–0:20)** Nombres, modalidad y problema: "contar la frecuencia de cada palabra en un archivo de 10.5 millones de palabras".
2. **(0:20–2:30)** Recorran el código con letra grande:
   - Lectura del archivo a un arreglo, fuera del tiempo.
   - Dónde empieza y dónde termina la medición del tiempo.
   - La parte paralela:
     - OpenMP: `#pragma omp parallel`, reparto en bloques y `critical`.
     - MPI: `MPI_Scatterv`, conteo local, `MPI_Gatherv` y el equipo en que corre cada proceso.
     - CUDA: el kernel, la memoria compartida y las operaciones atómicas.
3. **(2:30–3:00)** Muestren las características del equipo:
   - Linux: `lscpu` o `nproc`. Windows: Administrador de tareas → Rendimiento.
   - MPI: las 4 IP.
   - CUDA: `nvidia-smi`.
4. **(3:00–4:30)** Compilen y ejecuten. Muestren la tabla de frecuencias y el **TIEMPO DE PROCESAMIENTO** al final.
5. **(4:30–5:00)** Conclusión breve: cómo se compara este tiempo con el secuencial.

## Subir a GitHub

Repositorio: https://github.com/Bebote219063/contador-palabras

```bash
git init
git add .
git commit -m "Contador de palabras: secuencial, OpenMP, MPI y CUDA"
git branch -M main
git remote add origin https://github.com/Bebote219063/contador-palabras.git
git push -u origin main
```

Sin `git` también se puede subir desde la página: en el repositorio vacío, elijan *uploading an existing file* y arrastren el contenido de la carpeta.

El repositorio debe ser **público**. `palabras.txt` no se sube porque pesa unos 74 MB; se regenera con el generador.
