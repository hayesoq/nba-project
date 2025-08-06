
.PHONY: features cluster app clean

features:
	python src/ingest_bbref.py --raw_dir data/raw --out data/processed/centers_2024_25_features.csv

cluster:
	python src/cluster_kmeans.py --features data/processed/centers_2024_25_features.csv --out_dir models --plots data/processed

app:
	streamlit run app/streamlit_app.py

clean:
	rm -rf data/processed/*
	rm -rf models/*
