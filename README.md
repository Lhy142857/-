
# -
结合长期记忆和外部知识库构建的智能体
## 📖 项目简介
**MedSeg‑Agent 整套系统分为三大模块：**

- **Module1（Mem0）长期记忆模块**：实验历史持久化、向量检索，记录每轮分割实验配置与指标
- **Module2（RAGFlow）知识层模块**：基于 RAGFlow 构建可引用医学科研知识库，论文、数据集、指标规范检索，证据不足拒答
- **Module3（FastAPI 编排 / CLI 执行模块）**：整体编排、意图路由、Human‑in‑the‑loop 安全工具执行，串联记忆、知识库、分割训练脚本

> 💡 **重要定位：本项目不实现新的医学分割网络，复用已有 PyTorch 分割项目 (SDNAL‑Seg/MyNet)，在外部构建 Agent 科研闭环。**
> 真实训练、反向传播、指标计算完全交由原始 PyTorch 代码；Agent 只负责记忆、分析、规划、审批、安全调用执行。

## 核心设计原则

1. **真实工具结果优先级最高**：Dice/IoU 等实验指标只来源于 PyTorch 测试输出，禁止 LLM 编造实验数值。
2. **Human‑in‑the‑loop 两级授权**：AI 仅输出`proposed`实验建议；必须人工审批 + 最终`EXECUTE`确认，才可修改配置、启动 GPU 训练。
3. **事实与推测分离**：真实实验记录存入记忆；AI 分析、实验计划仅为候选，**必须验证后才持久化为正式记忆**。
4. **环境解耦隔离**：分割 CUDA 训练环境、Mem0‑Agent 环境、RAGFlow 容器环境互相隔离，使用 JSON 契约 + subprocess/HTTP 完成交互，规避依赖冲突。
5. **故障可降级可审计**：任意子模块异常返回告警，不伪造实验 / 知识结果；全链路操作保留审计日志。



## 📦 模块介绍

### Module 1｜Mem0 长期科研记忆模块

> 
> 负责存储、检索医学分割历史实验记录
> **技术栈：Python、Mem0、Qdrant‑embedded、Embedding (text‑embedding‑v4)**

- 将每轮真实实验输出`experiment_result.json`结构化存入向量库；存储字段：model、dataset、lr、batch、epochs、seed、Dice、IoU、Recall、Val Loss 等。
- 区分真实实验记录 / AI 分析 / 实验计划，通过`metadata`做硬过滤；**实验指标写入使用`infer=False`，禁止 LLM 改写数值**。
- 支持语义向量检索 + metadata 精确过滤，筛选同模型、同数据集、测试集真实历史实验，用于对比分析。
- 解决 Windows 本地 Qdrant 多进程文件锁，实现资源显式 close/re‑init 生命周期管理。
- 存储`experiment_execution`事件状态机：`not_started / running / failed / completed`，实现防重复执行，事件溯源审计。

> 
> 📄 输入契约：`experiment_result.json`，来自分割项目 test_model.py 测试脚本输出。
<img width="864" height="503" alt="image" src="https://github.com/user-attachments/assets/42fef10d-5140-47e1-8fc3-a572780083c7" />

### Module 2｜RAGFlow 可引用知识库模块

> 
> 科研知识 RAG 服务，论文、数据集、指标规范检索服务
> **技术栈：Docker Compose、RAGFlow v0.26.4、qwen‑max、text‑embedding‑v4、Elasticsearch、MySQL、MinIO、Valkey**

- 构建四类隔离知识库：
  - `methods_kb`：分割方法论文
  - `datasets_kb`：数据集官方论文、数据集划分、标注信息
  - `guidelines_kb`：医学分割指标定义、评测规范权威文献
  - `project_kb`：本项目已审核真实实验记录
- Elasticsearch 实现**向量 (0.8)+BM25 全文 (0.2) 混合检索**，相似度阈值 0.2，Top‑N=8。
- 编写 evidence‑only 提示词，强制基于检索证据回答；无充分证据执行拒答；返回文档名、页码、原文片段完整引用。
- 封装统一 Python 客户端`ragflow_client.py`，对外输出标准化契约`answer / grounded / refused / sources`。
- 构建**40 题回归评测集**，校验回答正确性、引用覆盖率、Top‑3 证据命中、拒答准确率；完成 40/40 全量通过验收。
- 区分官方来源与项目自定义实验事实，对 EBHI‑Seg 论文数值冲突做冲突审计记录。

2.1文档入库与索引建立
索引建立只发生在文档入库或重新解析阶段。RAGFlow 把 PDF 解析为 Chunk，调用 text-embedding-v4
为每个 Chunk 生成向量，再把 Chunk 正文、向量和来源元数据写入 Elasticsearch，同时建立全文倒排索
引和向量检索结构。
<img width="2400" height="1240" alt="image" src="https://github.com/user-attachments/assets/e65e152f-35b9-4bd2-85c5-aa856aaa2636" />
2.2用户查询与混合检索
用户问题一方面被 text-embedding-v4 编码成问题向量，另一方面经过关键词分析；Elasticsearch 分别
查询向量索引与全文倒排索引，再按当前配置合并分数、过滤低相关结果并返回 Top N 证据。
<img width="2400" height="1307" alt="image" src="https://github.com/user-attachments/assets/4f3aadab-6168-431b-8fb0-e499fec4b16d" />
2.3答案生成、引用与拒答
  RAGFlow 将 Top N 证据放入 Assistant 提示词的知识上下文。
  qwen-max 仅依据这些证据组织回答。
  客户端检查答案是否为空、是否命中固定拒答语、sources 是否存在。
  有依据则返回答案和引用；无充分依据则使用固定拒答语。

### Module 3｜编排 & 安全执行模块（本仓库）

> 
> 系统总编排层，提供 CLI 交互，串联 Module1、Module2、PyTorch 分割项目
> **技术栈：Python、FastAPI、Pydantic、subprocess、pathlib**

- 意图路由：区分文献问答、实验历史对比、AI 生成调参计划、执行训练测试等请求。
- **Human‑in‑the‑loop 安全执行**
  - 参数白名单：仅允许修改 learning_rate /batch_size/epochs /img_size/seed；禁止任意修改训练源码。
  - 修改 Config.py 前自动备份、语法 compile 校验；执行训练校验 fresh checkpoint（判断是否生成本轮新权重）。
  - 两级确认：`proposed(AI生成计划)` → `approved(人工审批)` → `EXECUTE(最终执行确认)`，`CANCEL`可随时终止，不改动任何配置。
- 跨环境调用：通过`subprocess`调用独立 Conda CUDA 分割环境，不合并 Python 虚拟环境，避免 Mem0 与 PyTorch 依赖冲突。
- 目标持久化：`agent_target.json`保存当前研究目标（model/dataset），重启程序不会重置。
- CLI 完整交互菜单，任务状态追踪、审计日志；可迁移 FastAPI 对外 HTTP 接口。

📂 项目目录结构
MedSeg‑Agent‑Total
├─ Module1‑Mem0‑Memory        # 模块一：长期记忆
│   ├─ research_agent.py      # CLI入口
│   ├─ agent_target.json      # 科研目标持久化
│   ├─ app/
│   │   ├─ agent.py
│   │   ├─ experiment_service.py
│   │   ├─ memory_service.py
│   │   ├─ llm_service.py
│   │   └─ tools.py
│   ├─ experiment_result.json
│   └─ experiment_results/    # JSON实验归档
│
├─ Module2‑RAGFlow‑Knowledge  # 模块二：RAG知识库
│   ├─ docker‑compose.yml
│   ├─ ragflow_client.py      # RAGFlow统一封装客户端
│   ├─ ragflow_eval.py        # 40题回归评测脚本
│   ├─ 01_Knowledge_Base/     # 知识库资料
│   ├─ 02_Evaluation/         # 评测结果
│   ├─ 03_Config/
│   └─ 04_Documentation/
│
├─ Module3‑Orchestrator       # 模块三：编排&执行【本仓库】
   ├─ app/
   │   ├─ main.py            # FastAPI入口
   │   ├─ deps.py
   │   ├─ routers/
   │   ├─ agent.py
   │   ├─ integrations/      # Module1/Module2适配器
   │   ├─ schemas/           # Pydantic数据模型
   │   └─ services/
   ├─ tools/
   ├─ tests/
   ├─ runtime/audit/         # 审计日志
   ├─ .env.example
   ├─ requirements.txt
   └─ README.md

## ⚙️ 环境准备与前置依赖

> 
> 三大模块各自独立虚拟环境，**禁止合并环境，防止依赖冲突**。

### 前置运行服务

1. Module1：Mem0 + Qdrant‑embedded 正常启动
2. Module2：Docker Compose 启动 RAGFlow 整套服务 (RAGFlow、Elasticsearch、MySQL、MinIO、Valkey)，完成知识库导入
3. 医学分割项目：SDNAL‑Seg，具备`train_model.py`、`test_model.py`，测试脚本输出标准`experiment_result.json`

### Module3 安装示例

```
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate

pip install -r requirements.txt
```

复制`.env.example`为`.env`，填写各模块服务地址、API‑KEY、分割项目路径。

### 启动方式

**CLI 模式（模块一，用于完整闭环调试）**

```
cd ../Module1‑Mem0‑Memory
python research_agent.py
```

**HTTP API 模式（模块三 FastAPI）**

```
cd Module3‑Orchestrator
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

访问接口文档：`http://127.0.0.1:8000/docs`


## 📝 核心数据契约

### 1. experiment_result.json（分割层输出 → Module1 记忆输入）

```
{
  "model": "MyNet",
  "dataset": "EBHI",
  "learning_rate":0.001,
  "batch_size":2,
  "epochs":10,
  "image_size":224,
  "seed":2,
  "best_epoch":6,
  "dice":0.8675,
  "iou":0.7785,
  "acc":0.8182,
  "recall":0.8556,
  "val_loss":0.3204,
  "metric_split":"test"
}
```

### 2. Module2 RAGFlow 客户端统一输出契约

```
{
  "answer":"...",
  "grounded":true,
  "refused":false,
  "sources":[
    {"document_name":"xxx.pdf","pages":[2],"quote":"原文片段"}
  ]
}
```


## ⚠️ 重要限制与风险提示

1. **本项目为科研原型系统，非生产环境，不用于临床医疗。**
2. AI 生成的实验 Plan 仅为科研假设，**必须人工审核参数合理性，确认 EXECUTE 才会启动 GPU 训练。**
3. Module1 Qdrant embedded 本地 Windows 存在文件锁风险，代码实现显式`close/re‑init`资源管理，跨进程执行前必须释放向量库句柄。
4. Module2 知识库回答不能替代原始论文阅读；知识库需要持续做来源治理更新。
5. 区分：**只有`source=experiment_auto`的记录才视为真实实验；AI 分析、计划属于推测，不参与指标对比。**




