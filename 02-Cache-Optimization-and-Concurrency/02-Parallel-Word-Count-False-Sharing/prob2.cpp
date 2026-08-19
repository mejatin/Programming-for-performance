#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <queue>
#include <string>
#include <pthread.h>
#include <vector>

using std::cerr;
using std::cout;
using std::endl;
using std::ios;

#define MAX_THREADS 64

struct alignas(64) PerThreadData {
    uint64_t word_count = 0;
    uint64_t line_count = 0;
    char padding[48];
};

PerThreadData thread_data_global[MAX_THREADS];

struct t_args {
  uint32_t tid;
};

std::queue<std::string> shared_pq;
pthread_mutex_t pq_mutex = PTHREAD_MUTEX_INITIALIZER;

void* thread_runner(void*);

void print_usage(char* prog_name) {
  cerr << "usage: " << prog_name << " <thread count> <input file>\n";
  exit(EXIT_FAILURE);
}

void fill_producer_buffer(std::string& input) {
  std::fstream input_file;
  input_file.open(input, ios::in);
  if (!input_file.is_open()) {
    cerr << "Error opening the top-level input file!" << endl;
    exit(EXIT_FAILURE);
  }

  std::filesystem::path p(input);
  std::string line;
  while (getline(input_file, line)) {
    if (!line.empty()) {
        shared_pq.push(p.parent_path() / line);
    }
  }
  input_file.close();
}

int main(int argc, char* argv[]) {
  if (argc != 3) {
    print_usage(argv[0]);
  }

  int thread_count = strtol(argv[1], NULL, 10);
  if (thread_count <= 0 || thread_count > MAX_THREADS) {
    cerr << "Invalid thread count. Please use a value between 1 and " << MAX_THREADS << ".\n";
    return EXIT_FAILURE;
  }
  std::string input = argv[2];

  fill_producer_buffer(input);

  pthread_t threads_worker[thread_count];
  t_args args_array[thread_count];

  for (int i = 0; i < thread_count; i++) {
    args_array[i].tid = i;
    pthread_create(&threads_worker[i], nullptr, thread_runner, (void*)&args_array[i]);
  }

  for (int i = 0; i < thread_count; i++) {
    pthread_join(threads_worker[i], NULL);
  }
  
  uint64_t total_words_processed = 0;
  uint64_t total_lines_processed = 0;
  
  for (int i = 0; i < thread_count; ++i) {
    cout << "Thread " << i << " counter: " << thread_data_global[i].word_count << '\n';
    total_words_processed += thread_data_global[i].word_count;
    total_lines_processed += thread_data_global[i].line_count;
  }

  cout << "Total words processed: " << total_words_processed << "\n";
  cout << "Total lines processed: " << total_lines_processed << "\n";

  return EXIT_SUCCESS;
}

void* thread_runner(void* th_args) {
  t_args* args = (t_args*)th_args;
  uint32_t thread_id = args->tid;

  PerThreadData* my_data = &thread_data_global[thread_id];

  while (true) {
    std::string fileName;

    pthread_mutex_lock(&pq_mutex);
    if (shared_pq.empty()) {
      pthread_mutex_unlock(&pq_mutex);
      break; 
    }
    fileName = shared_pq.front();
    shared_pq.pop();
    pthread_mutex_unlock(&pq_mutex);
    
    std::fstream input_file;
    input_file.open(fileName.c_str(), ios::in);
    if (!input_file.is_open()) {
      cerr << "Error opening input file: " << fileName << endl;
      continue;
    }

    std::string line;
    while (getline(input_file, line)) {
      my_data->line_count++;

      std::string delimiter = " ";
      size_t pos = 0;
      
      line += delimiter;

      while ((pos = line.find(delimiter)) != std::string::npos) {
        if (pos > 0) {
            my_data->word_count++;
        }
        line.erase(0, pos + delimiter.length());
      }
    }
    input_file.close();
  }

  pthread_exit(nullptr);
}
