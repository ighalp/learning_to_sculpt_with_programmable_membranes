#!/bin/bash
# builds the shell engine and the contact check
cd "$(dirname "$0")"
c++ -std=c++17 -O3 -march=native -fPIC -shared shell.cpp -o libshell.dylib
c++ -std=c++17 -O3 -fPIC -shared ../../Closed_head_solver\ \(1\)/local_contact.cpp -o libcontact.dylib
c++ -std=c++17 -O3 -march=native -fPIC -shared contact.cpp -o libcontact_barrier.dylib
c++ -std=c++17 -O3 -fPIC -shared spchol.cpp -o libspchol.dylib -framework Accelerate
c++ -std=c++17 -O3 -march=native -fPIC -shared magnet.cpp -o libmagnet.dylib
