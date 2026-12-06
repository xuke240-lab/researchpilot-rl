# D11 阅读提示：RoPE与缓存

`apply_rope`输入[B,H,T,D]，D必须为偶数。把最后一维分成(D/2)对坐标，每对是二维旋转：

```
even' = even*cos(angle) - odd*sin(angle)
odd'  = even*sin(angle) + odd*cos(angle)
```

不同坐标对使用不同频率；位置增加，旋转角增加。二维正交旋转保持norm。注意力里的Q/K都旋转，V不旋转。

缓存K/V形状[B,H,P,D]；新增T个token时，Q/K位置从P开始，新K/V拼到旧缓存后。mask形状[T,P+T]，不是简单取[T,T]下三角。测试既覆盖一次一个token，也覆盖一次追加多个token。

思考：如果缓存长度P=5、新增T=2，第一行query允许看到哪些key？答案：key绝对位置0到5；第二行允许0到6。
