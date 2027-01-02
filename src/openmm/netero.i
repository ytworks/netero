%module(package="openmm_uma") bindings

%{
#include "OpenMM.h"
#include "OpenMMAmoeba.h"
#include "OpenMMDrude.h"
#include "openmm/RPMDIntegrator.h"
#include "openmm/RPMDMonteCarloBarostat.h"
#include "openmm/DPDIntegrator.h"
#include "openmm/serialization/SerializationNode.h"
#include "openmm/serialization/SerializationProxy.h"
#include "openmm/serialization/XmlSerializer.h"
#include "UmaForce.h"
using namespace OpenMM;
%}

%include "std_string.i"
%include "std_vector.i"
%import(module="openmm") "swig/OpenMMSwigHeaders.i"

%exception {
    try {
        $action
    } catch (const std::exception& ex) {
        PyErr_SetString(PyExc_RuntimeError, ex.what());
        SWIG_fail;
    }
}

namespace std {
    %template(AtomicIndices) vector<int>;
}

%ignore netero::UmaForce::getAtomicNumbers;
%include "UmaForce.h"

// System.getForce() returns OpenMM::Force for third-party types.
%extend netero::UmaForce {
    static netero::UmaForce& cast(OpenMM::Force& force) {
        return dynamic_cast<netero::UmaForce&>(force);
    }
    static bool isinstance(OpenMM::Force& force) {
        return dynamic_cast<netero::UmaForce*>(&force) != nullptr;
    }
}
