# Data

Raw market data is **not** included in this repository (HistData's terms do not
allow redistribution, and the files are several hundred MB).

## Getting the data

1. Go to [HistData.com — Generic ASCII, 1-minute bars](https://www.histdata.com/download-free-forex-data/?/ascii/1-minute-bar-quotes).
2. Pick a pair (e.g. **EUR/USD**) and download each year you need (2012–2021 were used here).
3. Unzip and place the CSVs directly in this folder, keeping the original names:

```
data/
├── DAT_ASCII_EURUSD_M1_2012.csv
├── DAT_ASCII_EURUSD_M1_2013.csv
└── ...
```

Each file is semicolon-separated with no header:

```
20120102 020000;1.293240;1.293810;1.293240;1.293320;0
```

(`DateTime;Open;High;Low;Close;Volume`, timestamps in EST without DST.)

## Using your own data

Any 1-minute OHLC CSV with a timestamp column works via
`DataLoader.load_merged_csv(path)`. Set `DATA_SOURCE = "merged"` in the
notebook's configuration cell.
