// Arrays and tuples of interfaces are stored in an existential, next to an ordinary implementation
// (`IFoo`) and as the only implementation (`ISingle`).

//TEST:COMPARE_COMPUTE(targets=all, filecheck-buffer=CHECK):-output-using-type

//TEST_INPUT:ubuffer(data=[0 1 2 3], stride=4):name=inputBuffer
RWStructuredBuffer<int> inputBuffer;

//TEST_INPUT:ubuffer(data=[0 0 0 0 0 0 0 0], stride=4):out,name=outputBuffer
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

struct D : IFoo
{
    float get() { return 7.0f; }
}

extension Array<IBar, 2> : IFoo
{
    float get() { return this[0].value() + this[1].value(); }
}

extension Tuple<IBar, float> : IFoo
{
    float get() { return this._0.value() + this._1; }
}

IFoo makeFoo(int k)
{
    if (k == 0)
        return D();
    if (k == 3)
    {
        Tuple<IBar, float> pair;
        pair._0 = makeBar(k);
        pair._1 = 0.5f;
        return pair;
    }
    IBar bars[2] = { makeBar(k), makeBar(k + 1) };
    return bars;
}

interface ISingle
{
    float first();
}

extension Array<IBar, 2> : ISingle
{
    float first() { return this[0].value(); }
}

ISingle makeSingle(int k)
{
    IBar bars[2] = { makeBar(k), makeBar(k + 1) };
    return bars;
}

[shader("compute"), numthreads(4, 1, 1)]
void computeMain(uint3 tid: SV_DispatchThreadID)
{
    int k = inputBuffer[tid.x];
    outputBuffer[2 * tid.x] = makeFoo(k).get();
    outputBuffer[2 * tid.x + 1] = makeSingle(k).first();
}

// CHECK: 7.0
// CHECK-NEXT: 2.0
// CHECK-NEXT: 3.0
// CHECK-NEXT: 1.0
// CHECK-NEXT: 4.0
// CHECK-NEXT: 2.0
// CHECK-NEXT: 2.5
// CHECK-NEXT: 2.0
