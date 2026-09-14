.PHONY: demo db init test api clean
demo:            ## 生成合成数据并跑通全链路
	python scripts/make_demo_data.py && python run_demo.py
db:              ## 起 PostGIS + TimescaleDB
	docker compose up -d
init:            ## 建库建表并把 data/processed 灌进去
	python scripts/init_db.py && python -m corridor.etl.load_all
test:
	pytest -q
api:             ## 起后端，浏览器打开 http://127.0.0.1:8000
	uvicorn corridor.api:app --reload --app-dir src
clean:
	rm -rf outputs/* models/* web/data/bundle.json
