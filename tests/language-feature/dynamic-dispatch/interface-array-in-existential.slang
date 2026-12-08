// An array of interfaces that conforms to an interface through an extension is stored in an
// existential next to an ordinary implementation.

//TEST:COMPARE_COMPUTE(targets=all, filecheck-buffer=CHECK):-output-using-type

//TEST_INPUT:ubuffer(data=[0 1 2], stride=4):name=inputBuffer
RWStructuredBuffer<int> inputBuffer;

//TEST_INPUT:ubuffer(data=[0 0 0], stride=4):out,name=outputBuffer
RWStructuredBuffer<float> outputBuffer;

interface IBar
{
    float value();
}

struct B : IBar
{
    float v;
    float value() { return v; }
}

struct C : IBar
{
    float value() { return 2.0f; }
}

IBar makeBar(int k)
{
    if (k == 1)
        return B(1.0f);
    return C();
}

interface IFoo
{
    float get();
}

extension Array<IBar, 2> : IFoo
{
    float get() { return this[0].value() + this[1].value(); }
}

struct D : IFoo
{
    float get() { return 7.0f; }
}

IFoo makeFoo(int k)
{
    if (k == 0)
        return D();
    IBar bars[2] = { makeBar(k), makeBar(k + 1) };
    return bars;
}

[shader("compute"), numthreads(3, 1, 1)]
void computeMain(uint3 tid: SV_DispatchThreadID)
{
    outputBuffer[tid.x] = makeFoo(inputBuffer[tid.x]).get();
}

// CHECK: 7.0
// CHECK-NEXT: 3.0
// CHECK-NEXT: 4.0
