// An implementation of an interface gets its witness table while type-flow propagates, after
// type-flow has taken the union of all implementations. `G<TagA>` exists once `makeG` is
// specialized, which the calls through `late0` to `late3` delay.

//TEST:COMPARE_COMPUTE(targets=all, filecheck-buffer=CHECK):-output-using-type

//TEST_INPUT:ubuffer(data=[0 1 2 3], stride=4):name=inputBuffer
RWStructuredBuffer<int> inputBuffer;

//TEST_INPUT:ubuffer(data=[0 0 0 0], stride=4):out,name=outputBuffer
RWStructuredBuffer<float> outputBuffer;

interface ITag
{
    float scale();
}

struct TagA : ITag
{
    float scale() { return 1.0f; }
}

ITag makeTag(int k)
{
    return TagA();
}

interface IBar
{
    float value();
}

struct B : IBar
{
    float v;
    float value() { return v; }
}

struct G<Tg : ITag> : IBar
{
    float a;
    float b;
    float c;
    float d;
    float value() { return a + b + c + d; }
}

IBar makeG<Tg : ITag>(Tg tag)
{
    return G<Tg>(1.0f, 2.0f, 3.0f, 4.0f);
}

interface IFoo
{
    associatedtype Data;
    Data make(int k);
    float use(Data d);
}

struct Plain : IFoo
{
    typealias Data = float;
    float make(int k) { return 7.0f; }
    float use(float d) { return d; }
}

struct WithInterface : IFoo
{
    typealias Data = IBar;
    IBar make(int k) { return B(float(k)); }
    float use(IBar d) { return d.value(); }
}

IFoo makeFoo(int k)
{
    if (k == 0)
        return Plain();
    return WithInterface();
}

float run<T : IFoo>(T foo, int k)
{
    let d = foo.make(k);
    return foo.use(d);
}

float late3(int k) { return makeG(makeTag(k)).value(); }
float late2(int k) { return late3(k); }
float late1(int k) { return late2(k); }
float late0(int k) { return late1(k); }

[shader("compute"), numthreads(4, 1, 1)]
void computeMain(uint3 tid: SV_DispatchThreadID)
{
    int k = inputBuffer[tid.x];
    IFoo foo = makeFoo(k);
    let unused = foo.make(k);
    outputBuffer[tid.x] = run(foo, k) + 100.0f * late0(k);
}

// `late0` returns 10. `run` returns 7 for `Plain` (k = 0) and k for `WithInterface`.
// CHECK: 1007.0
// CHECK-NEXT: 1001.0
// CHECK-NEXT: 1002.0
// CHECK-NEXT: 1003.0
