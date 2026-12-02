# Deploying to AWS EC2

This guide runs the existing `docker-compose.yml` (API + Ollama) on a single EC2 instance. No code changes are needed.

> Status: guide only. Nothing here has been deployed yet. Once you complete it, add the live URL and the date to the README.

## 1. Choose an instance

| Goal | Instance | Notes |
|---|---|---|
| Full RAG with `llama3.2:3b` | `t3.large` (2 vCPU, 8 GB RAM) | The 3B model needs several GB of RAM. CPU answers take a few seconds each. |
| Cheapest live demo | `t3.medium` (4 GB) + `RAG_LLM=llama3.2:1b` | Smaller model, lower answer quality. |
| Free tier only | `t2.micro` / `t3.micro` (1 GB) | Too small for any Ollama LLM. Use it only to show `/health` and `/ingest`; `/ask` needs the LLM. |

Neither the `t3.medium` nor the `t3.large` is in the free tier. Check the current hourly price for your region on the [EC2 pricing page](https://aws.amazon.com/ec2/pricing/on-demand/) and **stop the instance when you are not demoing**.

## 2. Launch

1. EC2 console, then **Launch instance**: Ubuntu 24.04 LTS, the instance type above, and a 30 GB gp3 disk (model files are a few GB).
2. Security group inbound rules:
   - SSH (22) from **My IP** only
   - Custom TCP 8000 from **My IP** (or 0.0.0.0/0 only while you are demoing)
   - **Do not open 11434** (Ollama) to the internet.
3. Create or choose a key pair, then launch.

## 3. Install Docker and run

```bash
ssh -i your-key.pem ubuntu@<public-ip>
sudo apt-get update && sudo apt-get install -y docker.io docker-compose-v2 git
sudo usermod -aG docker ubuntu && newgrp docker

git clone https://github.com/Aditya13956/rag-doc-assistant.git && cd rag-doc-assistant
docker compose up -d --build
docker compose exec ollama ollama pull llama3.2:3b
docker compose exec ollama ollama pull nomic-embed-text
```

For the `t3.medium` option, pull `llama3.2:1b` instead and set `RAG_LLM=llama3.2:1b` under `api:` → `environment:` in `docker-compose.yml`.

## 4. Smoke test

```bash
curl http://<public-ip>:8000/health
curl -F "files=@README.md" http://<public-ip>:8000/ingest
curl -H 'content-type: application/json' \
     -d '{"question":"Which retriever had the best Recall@5?"}' \
     http://<public-ip>:8000/ask
```

The interactive API docs are at `http://<public-ip>:8000/docs`.

## 5. Make it count on the README

After it works, add a short **Live demo** line at the top of `README.md` with the URL, the instance type and the date. Also record what you measured yourself, such as the time per `/ask` on that instance. Only list numbers you actually observed.

## 6. Shut down

```bash
docker compose down     # on the instance
```

Then **Stop** the instance in the EC2 console (or **Terminate** it to stop all charges, including the disk).
