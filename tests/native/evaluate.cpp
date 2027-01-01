#include "netero.h"
#include <filesystem>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <cstdlib>
using namespace std;
int main(int argc,char** argv) try {
    if (argc!=6 && argc!=7) throw runtime_error("usage: uma_eval FILE Z_LIST TASK CHARGE SPIN [TRACE_DIR]");
    stringstream z(argv[2]); string field;
    vector<int> numbers;
    while (getline(z,field,',')) numbers.push_back(stoi(field));
    netero::Engine engine(argv[1],numbers,argv[3],stoi(argv[4]),stoi(argv[5]));
    if (argc==7) {filesystem::create_directories(argv[6]); engine.trace(argv[6]);}
    vector<double> f(3*numbers.size());
    string line;
    while (getline(cin,line)) {
        stringstream in(line); double v;
        vector<double> x; while(in>>v) x.push_back(v);
        if (!in.eof() || (x.size()!=f.size() && x.size()!=f.size()+9)) throw runtime_error("invalid frame");
        auto box=x.size()==f.size()?nullptr:x.data()+f.size();
        auto E=engine.evaluate(x.data(),box,f.data());
        if (getenv("NETERO_CHECK_ENERGY") && engine.evaluate(x.data(),box,nullptr)!=E)
            throw runtime_error("energy changed without forces");
        cout<<setprecision(16)<<"{\"energy\":"<<E<<",\"forces\":[";
        for (size_t i=0;i<f.size();++i) cout<<(i?",":"")<<f[i];
        cout<<"],\"edges\":"<<engine.edges()<<",\"rebuilds\":"<<engine.rebuilds()<<"}"<<endl;
    }
    return 0;
} catch (const exception& ex) {cerr<<ex.what()<<endl; return 1;}
