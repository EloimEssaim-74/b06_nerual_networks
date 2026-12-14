# engine.py
class Value:
    '''存储单个简单值和对应的梯度和相互关系等'''

    def __init__(self,data,_children = (), _op = ''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda:None
        self._prev = set(_children)
        self._op = _op

    '''一些常规的运算操作和相关的_backward定义'''
    # 加法
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data+other.data,(self, other,),'+')

        def _backward():
            self.grad +=out.grad
            other.grad+=out.grad
        out._backward = _backward

        return out

    # 乘法
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self,other,),'*')

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward

        return out

    # 幂运算
    def __pow__(self,other):
        assert isinstance(other, (int,float)),"只支持 int/float 数据类型的幂运算"
        out = Value(self.data **other, (self,), f"**{other}")

        def _backward():
            if other != 0:
                self.grad += other * self.data ** (other - 1) * out.grad
        out._backward = _backward

        return out

    # relu复杂平滑曲线函数, 主要的训练目标
    def relu(self):
        out = Value(0 if self.data<0 else self.data, (self,), 'ReLU')

        def _backward():
            self.grad +=(out.data>0) *out.grad
        out._backward = _backward

        return out

    # 一个全局的反向传播函数
    def backward(self):
        # 先从传入节点开始(通常是根节点)构建整个算式的拓扑图
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    if child._prev:  # 反向传播的执行是将本节点的grad按导数性质传播到前一层的数据中, 而对于叶子节点的反向传播是没有意义的, 此处可以剪除叶子节点
                        build_topo(child)
                topo.append(v)
        build_topo(self)

        # 初始化梯度值, 将根节点(最终结果)的grad设为1
        self.grad = 1.0

        # 反向遍历拓扑结构, 对每个节点进行局部反向传播
        for v in reversed(topo):
            v._backward()


    # 取相反数
    def __neg__(self):
        return self*-1
    # add转换
    def __radd__(self, other): # other+self
        return self +other

    # 减法
    def __sub__(self,other): # self-other
        return self+(other * -1)


    # 减法转换
    def __rsub__(self,other):
        return other +(self *-1)

    # 乘法转换
    def __rmul__(self,other):
        return self *other


    # 除法算数表达
    def __truediv__(self,other):
        return self *(other ** -1)

    # 除法转换
    def __rtruediv__(self,other):
        return other * self **-1
    # 字符串转换
    def __repr__(self):
        return f"Value(data = {self.data}, grad = {self.grad})"
