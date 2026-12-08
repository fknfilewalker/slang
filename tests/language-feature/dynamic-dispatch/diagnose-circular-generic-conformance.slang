// A generic conformance that only specialization applies to `IFoo[2]` makes `IFoo` hold itself.

//TEST:SIMPLE(diag=CHECK): -target spirv -stage compute -entry computeMain
//TEST:SIMPLE(diag=CHECK): -target hlsl -stage compute -entry computeMain

RWStructuredBuffer<int> inputBuffer;
RWStructuredBuffer<float> outputBuffer;

interface IFoo
//CHECK:  ^^^^ interface has cyclic dependency on itself
//CHECK:  ^^^^ interface 'IFoo' has cyclic dependency on itself through its implementations.
{
    float get();
}

struct A : IFoo
{
    float get() { return 1.0f; }
}

extension<T> Array<T, 2> : IFoo
{
    float get() { return 2.0f; }
}

IFoo makeFoo(int k)
{
    if (k == 0)
        return A();
    IFoo foos[2] = { A(), A() };
    return foos;
}

[shader("compute"), numthreads(1, 1, 1)]
void computeMain(uint3 tid: SV_DispatchThreadID)
{
    outputBuffer[tid.x] = makeFoo(inputBuffer[tid.x]).get();
}
