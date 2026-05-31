import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app.pipeline.vectorstore import vector_store

K8S_DOCS = [
    {
        "content": "CrashLoopBackOff means a container is crashing repeatedly. Common causes: 1) Application error on startup, 2) Missing environment variables, 3) OOMKilled memory limit too low, 4) Failed liveness probe. Fix: kubectl describe pod <name> to see events, kubectl logs <name> --previous for crash logs.",
        "source": "k8s-troubleshooting",
        "topic": "pod-errors",
    },
    {
        "content": "OOMKilled means container exceeded its memory limit. Fix: 1) Increase memory limit in deployment spec resources.limits.memory, 2) Optimize application memory usage, 3) Check for memory leaks with kubectl top pods, 4) Set requests equal to limits for guaranteed QoS class.",
        "source": "k8s-troubleshooting",
        "topic": "memory",
    },
    {
        "content": "ImagePullBackOff means Kubernetes cannot pull the container image. Causes: wrong image name or tag, private registry without credentials, registry unavailable. Fix: kubectl create secret docker-registry regcred --docker-server=<server> --docker-username=<user> --docker-password=<pass>",
        "source": "k8s-troubleshooting",
        "topic": "images",
    },
    {
        "content": "Horizontal Pod Autoscaler HPA automatically scales pods based on CPU or memory. Setup: kubectl autoscale deployment <name> --cpu-percent=50 --min=2 --max=10. Requires metrics-server installed. Checks metrics every 15 seconds.",
        "source": "k8s-scaling",
        "topic": "autoscaling",
    },
    {
        "content": "Kubernetes Persistent Volumes PV and Persistent Volume Claims PVC provide storage. PVC requests storage, PV provides it. StorageClass enables dynamic provisioning. Access modes: ReadWriteOnce single node, ReadWriteMany multiple nodes needs NFS.",
        "source": "k8s-storage",
        "topic": "storage",
    },
    {
        "content": "kubectl top command shows resource usage. kubectl top nodes shows CPU and memory per node. kubectl top pods shows all pod usage. Requires metrics-server. Set resource requests and limits in pod spec under containers resources. CPU in millicores 500m equals 0.5 CPU.",
        "source": "k8s-monitoring",
        "topic": "resources",
    },
    {
        "content": "Kubernetes Services provide stable network endpoints. ClusterIP internal only. NodePort exposes on node IP. LoadBalancer external cloud load balancer. Ingress HTTP HTTPS routing with TLS termination. Use kubectl expose deployment or define Service manifest.",
        "source": "k8s-networking",
        "topic": "services",
    },
    {
        "content": "ConfigMaps store non-sensitive configuration. Secrets store sensitive data base64 encoded. Mount as volumes or inject as env vars. kubectl create configmap name --from-file=config.yaml. Use secretKeyRef and configMapKeyRef in env spec.",
        "source": "k8s-config",
        "topic": "configuration",
    },
    {
        "content": "Kubernetes RBAC controls access. Roles namespace and ClusterRoles cluster-wide define permissions. RoleBindings attach roles to users or serviceaccounts. kubectl auth can-i get pods --as=user. ServiceAccounts for pod-level API access.",
        "source": "k8s-security",
        "topic": "rbac",
    },
    {
        "content": "Node NotReady status indicates node health issues. Debug: kubectl describe node name. Common causes: kubelet stopped, disk pressure, memory pressure, network issues. Check conditions MemoryPressure DiskPressure PIDPressure NetworkUnavailable. kubectl drain for maintenance.",
        "source": "k8s-troubleshooting",
        "topic": "nodes",
    },
    {
        "content": "Deployment rollout strategies: RollingUpdate default gradually replaces pods zero downtime. Recreate kills all then creates new causes downtime. kubectl rollout status deployment name. kubectl rollout undo for rollback. maxSurge and maxUnavailable control rolling update speed.",
        "source": "k8s-deployments",
        "topic": "deployments",
    },
    {
        "content": "LangGraph is a framework for building stateful multi-actor applications with LLMs. StateGraph defines workflow as nodes functions and edges transitions. Supports conditional edges for branching. MemorySaver persists state. interrupt enables human-in-the-loop.",
        "source": "langgraph-docs",
        "topic": "langgraph",
    },
    {
        "content": "RAG Retrieval Augmented Generation improves LLM answers with retrieved context. Steps: embed query, search vector DB, inject docs into prompt, generate grounded answer. HyDE generates hypothetical answers before retrieval. Hybrid search combines dense and sparse vectors.",
        "source": "rag-guide",
        "topic": "rag",
    },
    {
        "content": "Groq provides fast LLM inference free 6000 requests per day. Models: llama-3.3-70b-versatile best quality, llama-3.1-8b-instant fastest. Use langchain-groq ChatGroq model llama-3.3-70b-versatile. Temperature 0 for deterministic SQL and routing.",
        "source": "groq-docs",
        "topic": "groq",
    },
    {
        "content": "Network Policies control pod to pod traffic. Default all traffic allowed. Deny-all policy select all pods with empty podSelector no ingress egress rules. Requires CNI plugin supporting NetworkPolicy like Calico Cilium or Weave.",
        "source": "k8s-networking",
        "topic": "network-policy",
    },
]


def main():
    print("Seeding Qdrant with Kubernetes knowledge base...")
    texts = [doc["content"] for doc in K8S_DOCS]
    metas = [{"source": doc["source"], "topic": doc["topic"]} for doc in K8S_DOCS]
    count = vector_store.upsert(texts, metas)
    print(f"Ingested {count} documents successfully!")
    info = vector_store.collection_info()
    print(f"Collection info: {info}")


if __name__ == "__main__":
    main()