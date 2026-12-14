# 默写：从空白开始，写出完整链路。
#
# 规则：
#   1. 不许打开 agent.py
#   2. 不许打开 mychain.py（那是写完后用来核对的，不是参考）
#   3. 允许查 OpenAI 官方文档（参数名、返回结构可以查，不算作弊）
#   4. 卡住超过 10 分钟 -> 只允许看 agent.py 的【一个】函数，看完立刻关掉再写
#   5. 每一阶段都要能跑通，才进下一阶段
#
# 目标（按顺序）：
#   S1  发一条 "你好"，打印模型回复
#   S2  带上工具定义，打印 tool_calls
#   S3  执行工具 + 回填一条 tool 消息 + 再请求一次，拿到回答
#   S4  包成循环，跑到模型不再调工具为止
#
# 数据（直接用，别在这儿花时间）：
#   SERVICES = {
#       "checkout-api": {"status": "degraded", "replicas": 6, "healthy": 4},
#       "payment-api":  {"status": "healthy",  "replicas": 4, "healthy": 4},
#       "order-worker": {"status": "unhealthy","replicas": 3, "healthy": 0},
#   }
#   METRICS = {
#       "checkout-api": {"latency_p95_ms": 1180, "error_rate": 0.12},
#       "payment-api":  {"latency_p95_ms": 980,  "error_rate": 0.04},
#       "order-worker": {"queue_lag": 42000, "error_rate": 0.01},
#   }
