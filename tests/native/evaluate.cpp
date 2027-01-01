#include "netero.h"
#include "network.h"
#include <filesystem>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <cstdlib>
using namespace std;
int main(int argc,char** argv) try {
    if (argc==4 && string(argv[1])=="--windows") {
        int count=stoi(argv[2]),limit=netero::chunkLimit(stoi(argv[3]));
        for(int i=0;;) {
            auto win=netero::Window::cover(i,count,limit);
            if (!win.count) break;
            cout<<win.start<<" "<<win.count<<endl;
            i+=win.count;
        }
        return 0;
    }
    if (argc!=6 && argc!=7) throw runtime_error("usage: uma_eval FILE Z_LIST TASK CHARGE SPIN [TRACE_DIR]");
    stringstream z(argv[2]); string field;
    vector<int> numbers;
    while (getline(z,field,',')) numbers.push_back(stoi(field));
    netero::Engine engine(argv[1],numbers,argv[3],stoi(argv[4]),stoi(argv[5]),
                            getenv("NETERO_TEST_CHUNK")?stoi(getenv("NETERO_TEST_CHUNK")):4096,
                            getenv("NETERO_TEST_CACHE")?stoi(getenv("NETERO_TEST_CACHE")):256);
    if (argc==7) {filesystem::create_directories(argv[6]); engine.trace(argv[6]);}
    vector<double> f(3*numbers.size());
    string line;
    while (getline(cin,line)) {
        stringstream in(line); double v;
        vector<double> x; while(in>>v) x.push_back(v);
        if (!in.eof() || (x.size()!=f.size() && x.size()!=f.size()+9)) throw runtime_error("invalid frame");
        auto box=x.size()==f.size()?nullptr:x.data()+f.size();
        auto E=engine.evaluate(x.data(),box,f.data());
        auto builds=engine.geometryBuildCount(),hits=engine.geometryReuseCount();
        if (getenv("NETERO_CHECK_ENERGY") && engine.evaluate(x.data(),box,nullptr)!=E)
            throw runtime_error("energy changed without forces");
        cout<<setprecision(16)<<"{\"energy\":"<<E<<",\"forces\":[";
        for (size_t i=0;i<f.size();++i) cout<<(i?",":"")<<f[i];
        cout<<"],\"edges\":"<<engine.edges()<<",\"rebuilds\":"<<engine.rebuilds();
        if (getenv("NETERO_TEST_CACHE"))
            cout<<",\"geometry\":["<<engine.geometryCacheBytes()<<","<<engine.geometryCachedChunks()
                <<","<<builds<<","<<hits<<"]";
        cout<<"}"<<endl;
    }
    return 0;
} catch (const exception& ex) {cerr<<ex.what()<<endl; return 1;}
