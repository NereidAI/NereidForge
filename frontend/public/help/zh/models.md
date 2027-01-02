<!-- Copyright (C) 2026 NereidAI; SPDX-License-Identifier: Apache-2.0 -->

# 模型库

## 流程
1. 模型注册：训练完成自动注册，也可手动上传散文件、一个所选模型文件夹，或一个 .zip/.tar.gz/.tgz 压缩包。新版本还可从 Hugging Face、ModelScope、已配置的 NF S3 存储桶或管理员批准的 NFS 目录导入。
2. 版本管理：每个模型支持多版本，优化版本带目标设备与加速比信息。
3. 对比选型：版本表显示目标设备/加速比，选择最优版本。
4. 部署：选择版本和运行时，配置加速器与 Predictor 资源，由 NF 创建 KServe 服务和 Ingress。HuggingFace 目录通过 vLLM 部署，GGUF 通过 llama.cpp RPC 配合自行管理或由 NF 管理生命周期的既有 Worker 部署；两者均提供 OpenAI 兼容 API。

## 前提条件
- 手动上传仅支持格式目录中列出的模型文件；OpenVINO IR 必须包含同名 .xml/.bin，歧义压缩包需填写主制品路径。
- HuggingFace 制品包必须在模型根目录包含 `config.json`，并在包内至少包含一个 `.safetensors` 或 `.bin` 权重文件。NF 只校验这些目录规则，不保证模型架构或完整文件集一定能加载。请同时包含该模型在 vLLM 中运行所需的 tokenizer、生成配置、聊天模板、分片索引 JSON 和全部权重分片。
- 模型版本上传最多允许 1000 个散文件或压缩包展开条目。压缩包仍保留展开后总大小 1 GiB 的安全上限；该上限不是直接散文件上传的总大小限制。数据集上传使用独立的 200 文件策略。
- 普通上传及 Hub/S3 导入的 Predictor 通过 SigV4 从 NF S3 下载完整制品包，不使用 hostPath。目标部署命名空间必须已存在 `serving.model_s3_secret_name` 指定的 Secret，并包含 `serving.model_s3_access_key_key` 与 `serving.model_s3_secret_key_key` 配置的键。Chart 中这几项留空时，名称和键分别继承 `s3.existingSecret`、`s3.accessKeyKey`、`s3.secretKeyKey`。
- NFS 直连版本不复制到 S3，也不使用上述 S3 下载器或临时模型磁盘；Predictor 以只读方式挂载管理员配置的 NFS export。管理员可在**设置 → 存储 → NFS 模型库**中管理并测试根目录。独立运行的 API/Worker 进程需在其所在主机的相同精确路径只读挂载；Helm 部署需先在 `config.storage.model_nfs_roots` 中声明该根目录并重新发布两个 Deployment，使 Pod 获得卷，kubelet 会在运行各 Pod 的 Node 上完成挂载，无需挑选或逐台预挂载 Node。在设置页保存只会立即更新授权，不能给运行中的 Pod 增加卷。用户只能选择已授权根 ID 和相对目录，不能填写任意 server/export/hostPath。
- 自定义部署域名只能是不含协议、端口、路径和通配符的裸 DNS 主机名。未填写时，如果已配置 `platform_domain`，NF 可生成 `<模型>-<版本>.inference.<平台域名>`。
- 现有数据库必须先显式执行迁移 `001_model_versions_size_bytes_bigint`，再登记超过 PostgreSQL INTEGER 范围的制品包。新安装通过 ORM 建表时直接使用加宽后的列类型。

## 发布到训练基础模型池
- **模型注册中心**管理注册版本及其部署制品；**训练基础模型池**是训练任务可选择的权重集合。发布版本会以 `<模型>@<版本>` 的确定性名称添加池引用，不会复制、移动或迁移 S3 制品。
- 在版本对话框中选择**发布到训练基础模型**。已发布版本可调整池内状态和说明，也可取消发布。普通已认证用户只能管理其令牌所属租户的引用，修改 `X-Tenant-Id` 不能切换到其他租户；只有平台管理员可以上传手动池权重或删除托管池记录。
- 仅 `ready` 或 `deployed` 版本符合发布条件。CV 发布要求 S3 中的 `.pt` 或 `.pth` 检查点，可从已记录权重、主制品或同级文件中解析；分类模型还必须记录架构元数据。LLM/VLM 发布要求 S3 HuggingFace 目录根部存在 `config.json`，可从 `bundle_uri` 或主文件父目录解析。仅 ONNX、仅 GGUF、任务不受支持、制品缺失及 NFS 输入都会返回明确错误。
- 只有 Hub 记录而缺少本地 PostgreSQL 稳定 ID 的版本无法发布。现有数据库使用发布功能前必须执行迁移 `002_base_model_version_publication`。
- 取消发布仅删除池引用，保留注册元数据、检查点、HuggingFace 分片及全部源制品。模型或版本仍存在发布引用时不能删除；请先取消发布。

## 制品包与能力
- 文件夹上传只去掉所选最外层文件夹名，并保留其下全部相对路径。不要在同一次选择中混用文件夹和散文件，也不要把压缩包与其他文件一起上传。
- 压缩包通过路径、链接、重复项、文件数和解压大小校验后才登记，不会直接执行模型代码。
- 版本展开列表支持嵌套路径，可下载具体文件；试跑和部署也使用列表中的精确相对路径。
- 能力目录明确区分登记、下载、试跑、优化和部署。TensorRT engine 与 Ascend OM 当前仅支持登记和下载；存储成功不代表可部署。
- 编译制品可填写运行时约束 JSON（工具链、驱动、计算能力等），这些字段只是约束记录，不是兼容性验证。

## Hugging Face / ModelScope / S3 / NFS 版本导入
- 在版本对话框中选择远程来源，并在开始导入前点击**预览并校验**。预览会解析来源并校验完整清单，但不会复制模型字节；页面显示文件数、总大小、解析后的修订、格式、主制品以及每个文件的路径和大小。
- Hugging Face 与 ModelScope 仓库 ID 必须严格为 `owner/name`，不能填写网页 URL。修订可选，可为分支、标签或提交 SHA。创建导入时使用预览解析出的 SHA，确保异步 Worker 导入的是已审阅的同一修订。
- 可选 Hub Token 只写不读：NF 不会返回 Token，关闭对话框时浏览器会清除它，Worker 仅通过加密任务参数接收。导入完成、失败或取消后，NF 都会删除该 Token；因此私有仓库导入失败后，需要重新提供 Token 并提交新导入。不要把 Token 写入版本描述、元数据或共享截图。
- S3 源 URI 必须是已配置 NF 存储桶中的 `s3://<configured-bucket>/<object-or-prefix>`。该入口不是通用外部 S3 客户端，不接受任意端点、其他存储桶、Access Key 或 Secret Key。
- NFS 来源只显示当前租户获授权的管理员根目录。填写模型根的相对路径并预览后，NF 校验普通文件、路径穿越、符号链接越界、文件数、总大小和制品格式；正式导入只再次校验并登记，不复制或删除 NFS 文件。版本详情可浏览和流式下载这些原文件。
- NFS 直连部署保留完整相对目录，不需要把分片或 tokenizer 复制到 Predictor 临时磁盘。需要先转换的 `.pt` 检查点不能直接从 NFS 执行 ONNX 转换，请改用已就绪的 ONNX/OpenVINO 制品，或通过 S3 导入后转换。训练初始化、优化、评估和 CNN 预标注目前也只能读取 S3，会明确拒绝 NFS 选择；这些流程请使用 S3 登记版本。超过 PostgreSQL INTEGER 范围的 NFS 总大小同样必须先执行 BIGINT 迁移。
- 远程导入同样受模型版本最多 1000 个文件的限制。HuggingFace 格式目录必须在根目录包含 `config.json`，并至少包含一个 `.safetensors` 或 `.bin` 权重文件；GGUF 必须有 `.gguf` 主制品。如果存在多个受支持的主制品，请填写或选择相对于仓库/S3 根目录的准确路径后重新预览。嵌套路径会完整保留。
- 开始导入后会返回异步任务，页面轮询现有任务端点；任务完成后重新加载版本列表，失败或取消时显示任务错误。本地散文件、文件夹和压缩包上传保持不变，仍分别适用数据集 200 文件、模型 1000 文件的策略。

## LLM 部署：vLLM 与 llama.cpp RPC

### vLLM / HuggingFace
- 请选择 NVIDIA GPU。AMD、Intel 和 CPU 上的 HuggingFace 部署目前会被拒绝，因为这些路径尚未验证。
- GPU 数量、CPU request、内存 request、张量并行宽度和可选最大上下文长度均作用于一个 Predictor Pod。张量并行数默认等于所选 GPU 数，且不能超过 GPU 数；同时必须能放入单个节点。vLLM 的 CPU 和内存默认值分别为 8 和 32Gi。
- GPU 运行时的“Predictor 节点”默认为自动调度，也可选择一个已列出的就绪节点；选择后会生成硬性 `kubernetes.io/hostname` 约束。节点数量是可分配设备数，不是实时空闲卡数或显存保证；节点已满、被封锁或不可用时 Pod 会 Pending。物理卡号通常由设备插件和 Kubernetes 分配，NF 不提供任意卡号指定。CPU 主 Predictor 不支持节点固定。
- NF 只校验资源数量和张量并行布局，**不会**验证权重、KV cache、CUDA graph、运行时工作区以及所选 `max_model_len` 是否能放入显存。请阅读部署受理时返回的警告，并监控实际启动过程和内存使用。
- NF 将已列出的 S3 制品包字节数作为 ephemeral-storage request，仅用于调度容量下限；它不是磁盘用量上限，也不保证下载展开和运行时缓存一定足够。
- LLM 默认滚动等待时间为 120 分钟，由 `serving.llm_rollout_timeout_minutes` 配置，并同时作用于 Knative progress deadline、启动探针、KFP 等待和 Worker 就绪复核。该时间只是超时上限，不代表特定模型一定能在此时限内启动。

### GGUF / llama.cpp RPC
- GGUF 部署使用 API/UI 标签 `kserve-llama-cpp-rpc`；NF 在内部将其映射到自有的 `nereidforge-llama-cpp-rpc` ServingRuntime 对象。不要把 K8s 对象名当作 API 运行时选择值提交。
- llama.cpp 主 Predictor 仅使用 CPU，不申请 GPU，也不配置张量并行宽度。CPU 和内存默认值分别为 8 和 16Gi。可选的最大上下文长度对应 llama.cpp 的 `--ctx-size`。
- **高级性能参数**提供经过校验的固定映射：并行 slot（`--parallel`）、CPU 生成线程（`--threads`）、物理批大小（`--ubatch-size`）、K/V Cache 类型（`--cache-type-k`、`--cache-type-v`）、Flash Attention（`--flash-attn`）和投机解码（`--spec-type`，以及仅用于 `draft-mtp` 的 `--spec-draft-n-max`）。留空表示保留运行时默认值。MTP 要求当前 GGUF 含可用的 `nextn`/MTP 张量；ngram 模式依赖 prompt 文本匹配。这些选项可能降低质量、因后端不支持而启动失败、增加内存占用或降低并发吞吐，并不构成模型容量校验。NF 不接受任意 CLI 参数或环境变量覆盖。
- **受管 Worker** 会列出管理员目录中已启用的受管 RPC Worker、其配置节点和可用状态。可勾选一个或多个空闲 Worker；NF 会为每个选中的 Worker 建立独占租约并拉起其既有 Deployment。同一节点最多选择一个 Worker，因此选中数量不会超过 Worker 节点数。已被其他部署租用的选项不可选，繁忙端点会在入队前返回 HTTP 409。**手动端点** 可手动输入外部端点 `host:port` 或 `[IPv6]:port`，也可选择目录建议。端点中不能包含协议、路径、空白或逗号。管理员可在**设置 → 通用 → GGUF RPC Worker 目录**维护目录；受管条目需要填写节点信息。目录中的节点和名称只是说明，不代表自动发现的拓扑、GPU 或模型容量验证结果。所有 Worker 都必须能从 Predictor 访问；NF 不验证显存/内存容量或协议兼容性。
- RPC 选择控件提供**自动选择**、**受管 Worker**和**手动端点**三种方式。自动选择由 NF 自行挑选符合条件的已启用受管 Worker，可用节点过滤缩小范围；受管 Worker 允许部署者勾选具体的空闲目录条目；手动端点接受任意 `host:port` 条目。**没有后端过滤**：每个 Worker 都声明了自己运行的技术栈，因此选中 Worker 就等于选定了后端；自动选择只按节点收窄。
- 目录中的每个端点都是 RPC Worker 的一个**配置（profile）**：管理员声明的 `vendor`（`nvidia|amd|intel|cpu`）和 `backend`（`vulkan|cuda|hip|sycl|cpu`）描述该已运行端点或已绑定既有 Deployment 以何种后端提供 RPC。两者都是必填，且厂商决定可选后端——AMD 只能声明 Vulkan 或 ROCm/HIP，NVIDIA 只能 Vulkan 或 CUDA，Intel 只能 Vulkan 或 SYCL，CPU 配置只能 CPU。Vulkan 是唯一的跨厂商选项；厂商私有技术栈之间绝不混用。非法组合会被设置表单和 API 同时拒绝，因此不可能注册出一个无法运行的 Worker。可选的 `device_group` 用于关联**同一块物理 GPU** 的不同后端配置（例如同一张 Intel Arc 卡上的 Vulkan 与 SYCL 端点）。关联配置必须填写完全相同的 `device_group`，NF 才能在这些配置之间强制独占使用；独立显卡请留空。手动端点不受租约或设备组保护。
- 计算资源 API 还会返回尽力而为的设备组占用信息（`device_group_in_use`、`device_group_leased_by`）和在线 Deployment 身份信息（`backend_state`、`live_backend`、`live_backend_label`、`live_backend_image`、`backend_drift`、`drift_message`）。部署对话框会标记已被其他配置租用的设备组，并阻止明确存在漂移的配置；权威的失败关闭校验仍会在 NF 执行扩容前一刻运行。NF 不会通过修补在线 Worker 模板来消除漂移：管理员必须修正其标签/镜像，或选择其他配置。
- **Intel SYCL-over-RPC 兼容性警告：** SYCL RPC Worker 在很多量化 GGUF 模型上可能拒绝张量卸载（Worker 日志出现 `tensor->extra` 或不支持的张量类型等错误）。Intel Arc 上经过验证的 RPC 路径是基于 ANV/Mesa 的 **Vulkan**。当选中的或自动选定的 Worker 属于 Intel/SYCL 配置时，部署对话框会显示该警告。该警告是面向用户的兼容性提示，**不会**静默强制改用其他默认值：用于测试或确认兼容的模型时仍可明确选择 SYCL；在没有原生 CUDA/ROCm/HIP 时，Vulkan 也是跨厂商的可选路径。
- 未绑定 Deployment 的目录项仍是由管理员自行启停的外部 Worker。如需 NF 管理生命周期，请同时填写既有管理员 Deployment 的 namespace 和名称，并可填写用于就绪检查的 Service 名称（默认与 Deployment 同名）。该 namespace 还必须加入 `serving.rpc_worker_namespaces`；Helm 只会在这些 namespace 授予 Deployment 读取、scale 与对象更新，以及 Pod/Endpoint 读取权限。NF 绝不会创建 Worker Deployment；唯一可能修改的是绑定 Deployment 的容器资源限制，用于按条目 gpu_count（默认 1）调整，并在该 Worker 拉起前生效。本 Chart 会在 `serving.namespace` 授予 ISVC/Pod 只读权限；每个单独置备的租户 Predictor namespace（通常为 `nereidforge-<tenant>`）也必须为 NF API/Worker ServiceAccount 配置等价的只读 Role 和 RoleBinding，否则无法确认旧 Predictor 是否消失时，受管发布会按失败关闭策略返回 HTTP 503。
- 受管端点在部署任务入队前即被独占预留。端点繁忙、Deployment 期望副本数非零或无法确认旧 Predictor 状态时，发布会在滚动前失败。启动新的受管 revision 前，必须先卸载旧服务并等待旧 Predictor Pod 全部消失。失败、取消或卸载的消费者只有在 NF 确认 InferenceService 和所有非终止态 Predictor Pod 均已消失后才会缩容到零；释放状态持久化，并可在 Worker 重启后继续重试。
- **安全提示：** 上游 llama.cpp RPC 没有认证和加密。RPC 只能运行在可信私有网络中，并应通过网络策略或防火墙限制为 Predictor 与 Worker 之间的必要访问。不要把 RPC 端口暴露到公网。生成的 OpenAI 端点同样没有 NF 登录/TLS 保护；未配置适当的 TLS、认证、授权和网络控制前，不要将其暴露到公网。

## OpenAI 兼容端点
- 滚动完成后，模型页和部署页会在有域名时显示外部 `/v1` Base URL，并显示供集群内工作负载使用的 URL。请求中的模型名固定为 `model`。这些字段同时适用于 vLLM 与 llama.cpp RPC 服务。
- NF 当前按 KServe 默认 Predictor Service 命名规则生成集群内地址：`http://<isvc>-predictor-default.<namespace>.svc.cluster.local/v1`。生产依赖前，请在实际集群中核实 Service DNS。
- 在 Base URL 后追加 `/chat/completions`、`/completions` 或 `/models`。例如：
  ```bash
  curl http://llm.example.com/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"model","messages":[{"role":"user","content":"你好"}]}'
  ```
- 这些生成的推理 URL 不等同于带 NF API Key 认证的管理端点，默认使用 HTTP。未配置适当的 TLS、认证、授权和网络策略前，不要暴露到不受信任的网络。

## 查看部署详情
- 在**已部署模型服务**页点击任意一行即可打开参数详情。它按部署身份、资源与放置、部署产物、运行时参数、RPC Worker 分组，让运维者不必进集群就能回答"我到底部署了什么"。列表本身刻意收窄为状态、服务名、端点、操作四项，命名空间、运行时、节点、部署时间收进详情，避免互相争抢宽度。
- 详情同时展示**线上实际命令**：predictor 容器当前真正在执行的命令，直接读自 InferenceService。它是实况而非请求，两者不一致说明有人绕过 NereidForge 改了 InferenceService —— predictor 变慢或 OOM 时这正是要看的地方。凭据绝不会内联出现：NF 把每个密钥都作为环境变量引用传递。
- 创建于参数快照功能之前的部署会显示明确提示，而不是一块空白面板。此后的部署都会在版本行上记录每一项选择，该记录不受任务取消、被取代或清理的影响。

## 图片试跑
- 在具体版本的制品列表中选择**用图片试跑**，可选取数据集图片或上传本地图片。ML Backend 试跑链路目前只读取 S3，因此暂不支持 NFS 直连制品；可先下载文件，或通过 S3 登记版本后再试跑。
- **自动匹配**只使用已验证的内置 Decoder；也可手动选择内置 Decoder。无法识别时选择**自定义映射**，根据模型文档配置输入预处理、输出 tensor 和字段语义。
- 检测画框，实例分割绘制实例轮廓，语义分割叠加类别掩膜，分类显示 Top-K。未识别且未配置时不会猜测坐标或返回空白检测。
- 成功试跑后的 Decoder 选择按具体制品保存，下次打开自动复用；同一版本的其他制品互不影响。
- 上传时的 Model Source 只是模型家族提示，Input Shape 只是预处理/导出尺寸提示，两者都不能证明输出格式。

## 删除注册记录
- 只有 `default` 租户中启用且具备 `admin` 角色的本地内置 `admin` 可以删除整个模型或单个版本；租户管理员、operator 和 SSO 同名账号均无此权限。
- 删除整个模型会同时删除其所有注册版本。删除会归档 Hub 记录并移除 NF 记录，但保留 S3 制品字节。删除或取消 NFS 导入/版本绝不会删除管理员提供的源文件。
- 卸载同时会停止仍在运行的部署任务，并仅请求 KFP 终止该任务自己的运行。取消部署不会删除 InferenceService、模型记录或 S3/NFS 制品，只报告已确认的实时状态；`unknown` 表示无法读取 Kubernetes，不能据此认定对象已不存在。请先核对状态，再通过卸载删除实时服务。
- 已部署、部署中、卸载中或卸载失败且服务仍存在的版本必须先成功卸载；被训练基础模型发布引用的版本也必须先取消发布。遇到这两种 409 响应时，注册记录都不会被部分删除。

## 常见问题
- **部署后怎么访问？** 常规运行时使用返回的域名或 URL；vLLM 和 llama.cpp RPC 使用页面显示的 OpenAI `/v1` Base URL，模型名为 `model`。
- **运行时选哪个？** OpenVINO 是已验证的 CPU 路径；Triton 仍可用于受支持的 GPU 服务；vLLM 用于 HuggingFace 目录且需要 NVIDIA；`kserve-llama-cpp-rpc` 用于 GGUF，可搭配自行管理的外部 RPC Worker，或绑定由 NF 仅管理扩缩容的既有 Deployment。
- **NF 会检查模型是否能放入所选 GPU 吗？** 不会。NF 只检查资源语法、张量并行限制和目录结构；显存、KV cache、主机内存和磁盘容量仍由客户负责。
- **为什么提示 decoder mapping required？** 当前图没有可靠匹配的内置 Decoder。请手动选择已验证 Decoder，或根据实际输出 tensors 配置映射。

## 下一步
服务报告 Ready 后即可使用推理端点；也可以继续优化或评估其他版本。
