"""
Project Golem - Milvus向量数据库集成核心代码
============================================

从LanceDB迁移到Milvus的核心代码示例

本文件展示了将Project Golem从LanceDB迁移到Milvus向量数据库的核心代码部分。
主要改动包括：
1. 使用OpenAI API生成向量嵌入（替代本地sentence-transformers模型）
2. 使用Milvus存储和检索向量（替代LanceDB文件存储）
3. 实时向量搜索（替代预加载NumPy矩阵的余弦相似度计算）
"""

from pymilvus import MilvusClient
from pymilvus.milvus_client.index import IndexParams
from openai import OpenAI
import numpy as np

# ========== 配置部分 ==========
MILVUS_URI = "http://localhost:19530"
COLLECTION_NAME = "golem_memories"
EMBEDDING_DIM = 1536  # OpenAI text-embedding-3-small 模型的向量维度
OPENAI_API_KEY = "your-api-key-here"  # 从环境变量获取


# ========== 1. Milvus初始化与集合创建 ==========
def create_milvus_collection():
    """
    核心改动1：创建Milvus集合（Collection）
    替代原来的LanceDB文件存储
    """
    client = MilvusClient(uri=MILVUS_URI)

    # 如果集合已存在，先删除（可选）
    if client.has_collection(COLLECTION_NAME):
        client.drop_collection(COLLECTION_NAME)

    # 创建新集合，指定向量维度
    client.create_collection(
        collection_name=COLLECTION_NAME,
        dimension=EMBEDDING_DIM
    )
    print(f"✅ 创建集合: {COLLECTION_NAME}, 维度: {EMBEDDING_DIM}")
    return client


# ========== 2. 向量嵌入生成（OpenAI替代本地模型） ==========
def generate_embeddings(texts):
    """
    核心改动2：使用OpenAI API生成向量嵌入
    替代原来的本地sentence-transformers模型（无需GPU）
    """
    client = OpenAI(api_key=OPENAI_API_KEY)

    # 批量生成向量（OpenAI支持一次请求处理多个文本）
    response = client.embeddings.create(
        model="text-embedding-3-small",  # 1536维，性价比高
        input=texts
    )

    # 提取向量数据
    embeddings = [item.embedding for item in response.data]
    return np.array(embeddings)


# ========== 3. 向量数据插入Milvus ==========
def insert_vectors(client, texts, metadata):
    """
    核心改动3：将向量数据插入Milvus
    替代原来的LanceDB insert操作
    """
    # 生成向量
    vectors = generate_embeddings(texts)

    # 准备Milvus数据格式
    milvus_data = []
    for i, (text, vec) in enumerate(zip(texts, vectors)):
        milvus_data.append({
            "id": i,                    # 唯一标识符
            "text": text,                # 原始文本
            "title": metadata[i].get("title", f"doc_{i}"),
            "category": metadata[i].get("category", "default"),
            "vector": vec.tolist()       # 向量数据（1536维）
        })

    # 插入Milvus
    client.insert(
        collection_name=COLLECTION_NAME,
        data=milvus_data
    )
    print(f"✅ 插入 {len(milvus_data)} 条向量数据")


# ========== 4. 创建向量索引（加速搜索） ==========
def create_vector_index(client):
    """
    核心改动4：为向量字段创建索引
    这是Milvus高性能搜索的关键
    """
    index_params = IndexParams()
    index_params.add_index(
        field_name="vector",          # 向量字段名
        index_type="AUTOINDEX",       # 自动选择最优索引类型
        metric_type="COSINE"          # 余弦相似度（适合文本向量）
    )
    client.create_index(
        collection_name=COLLECTION_NAME,
        index_params=index_params
    )
    print("✅ 向量索引创建完成（COSINE相似度）")


# ========== 5. 向量搜索查询 ==========
def search_similar_vectors(query_text, limit=50):
    """
    核心改动5：使用Milvus进行向量搜索
    替代原来的NumPy矩阵余弦相似度计算
    """
    # 初始化客户端
    milvus_client = MilvusClient(uri=MILVUS_URI)
    openai_client = OpenAI(api_key=OPENAI_API_KEY)

    # 将查询文本转换为向量
    query_vec = openai_client.embeddings.create(
        model="text-embedding-3-small",
        input=query_text
    ).data[0].embedding

    # 在Milvus中搜索最相似的向量
    results = milvus_client.search(
        collection_name=COLLECTION_NAME,
        data=[query_vec],         # 查询向量（列表格式）
        limit=limit,              # 返回结果数量
        output_fields=["id", "text", "title", "category"]  # 返回的字段
    )

    # 提取结果
    # results[0] 是第一个查询向量的结果列表
    indices = [r['id'] for r in results[0]]
    scores = [r['distance'] for r in results[0]]  # distance越小越相似（余弦距离）
    texts = [r['entity'].get('text', '') for r in results[0]]

    return {
        "indices": indices,
        "scores": scores,
        "texts": texts
    }


# ========== 完整示例：从数据摄取到查询 ==========
def complete_example():
    """
    完整流程示例：展示从LanceDB迁移到Milvus的完整代码结构
    """
    print("=" * 60)
    print("Project Golem - Milvus集成核心代码示例")
    print("=" * 60)

    # 步骤1: 创建Milvus集合
    print("\n[1/5] 初始化Milvus集合...")
    client = create_milvus_collection()

    # 步骤2: 准备示例数据
    print("\n[2/5] 准备文档数据...")
    sample_texts = [
        "Python是一种高级编程语言",
        "Milvus是开源向量数据库",
        "OpenAI提供GPT大语言模型"
    ]
    sample_metadata = [
        {"title": "Python介绍", "category": "编程"},
        {"title": "Milvus介绍", "category": "数据库"},
        {"title": "OpenAI介绍", "category": "AI"}
    ]

    # 步骤3: 插入向量到Milvus
    print("\n[3/5] 生成向量并插入Milvus...")
    insert_vectors(client, sample_texts, sample_metadata)

    # 步骤4: 创建索引
    print("\n[4/5] 创建向量索引...")
    create_vector_index(client)

    # 步骤5: 执行搜索
    print("\n[5/5] 执行向量搜索...")
    query = "什么是向量数据库"
    results = search_similar_vectors(query, limit=3)

    print(f"\n查询: {query}")
    print("搜索结果:")
    for i, (idx, score, text) in enumerate(zip(
        results['indices'],
        results['scores'],
        results['texts']
    ), 1):
        print(f"  {i}. [相似度: {score:.4f}] {text[:50]}...")

    print("\n" + "=" * 60)
    print("✅ Milvus集成核心代码演示完成")
    print("=" * 60)


# ========== LanceDB vs Milvus 对比 ==========
"""
LanceDB实现（旧版）vs Milvus实现（新版）：
-------------------------------------------

| 方面 | LanceDB | Milvus |
|------|---------|--------|
| 连接方式 | `lancedb.connect("./db_path")` | `MilvusClient(uri="http://localhost:19530")` |
| 集合创建 | `db.create_table("table", data)` | `client.create_collection(name, dimension=1536)` |
| 向量存储 | 本地文件系统 | 服务器-客户端架构 |
| 插入数据 | `db.add(data)` | `client.insert(collection_name, data)` |
| 向量搜索 | `table.search(query_vec)` | `client.search(collection_name, data=[vec])` |
| 索引 | 自动创建 | 需显式创建 `create_index()` |

关键代码差异：
1. Milvus需要显式指定向量维度 (dimension=1536)
2. Milvus使用COSINE距离（越小越相似），LanceDB使用相似度分数
3. Milvus的search方法返回格式为 `results[0][i]`（多查询支持）
4. Milvus支持output_fields指定返回字段，LanceDB返回所有字段
"""


if __name__ == "__main__":
    # 运行完整示例（需要Milvus服务和OpenAI API密钥）
    # complete_example()

    print("\n提示：运行此示例需要：")
    print("1. Milvus服务运行在 localhost:19530")
    print("2. 设置 OPENAI_API_KEY 环境变量")
    print("3. 安装依赖: pip install pymilvus openai")
