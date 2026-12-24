# 題目二｜公車路線與站點設置規劃

**我會讓路線與站點一起決定。** 一個偏離主幹道的站值得設置，取決於乘客省下的步行成本能否抵過建設、營運與繞路成本。只看最短車程或只看乘客方便程度，都容易漏掉這種取捨。

## 正式題目「請說明」與作答位置

> **第一問**　你如何將這個問題建模成數學／演算法問題？

**[《數學建模與演算法選擇》](docs/數學建模與演算法選擇.md)**　[第 1 節](docs/數學建模與演算法選擇.md#1-從交通需求到最佳化模型)定義路網、決策變數、限制與每日成本函數。[第 2 節](docs/數學建模與演算法選擇.md#2-一個可以手算的反例)提供手算範例，[附錄](docs/數學建模與演算法選擇.md#milp)列出整數規劃模型。

> **第二問**　若要設計自動找出最佳路線與站點組合的系統，你會採用什麼策略或演算法？若有多種可能的做法也請列出並且比較優缺點與適用情境

| 作答內容 | 文件與章節 |
|---|---|
| 搜尋策略與解的品質 | [《數學建模與演算法選擇》](docs/數學建模與演算法選擇.md)　[第 3 節「如何自動搜尋」](docs/數學建模與演算法選擇.md#3-如何自動搜尋)、[第 4 節「怎麼判斷答案有多好」](docs/數學建模與演算法選擇.md#4-怎麼判斷答案有多好) |
| **五種方法的優缺點與適用情境** | [《數學建模與演算法選擇》](docs/數學建模與演算法選擇.md)　**[第 5 節「方法比較與採用時機」](docs/數學建模與演算法選擇.md#5-方法比較與採用時機)**、[第 6 節「模型能回答什麼，還缺什麼」](docs/數學建模與演算法選擇.md#model-limits) |
| 實驗依據與評估洞察 | [《實驗結果與分析》](docs/實驗結果與分析.md)　[第 1 節「怎麼讓比較公平」](docs/實驗結果與分析.md#1-怎麼讓比較公平)、[第 2 節「三種求解策略」](docs/實驗結果與分析.md#2-三種求解策略)、[第 3 節「站數與權重」](docs/實驗結果與分析.md#3-站數與權重)、[第 4 節「如何判斷還能改善多少」](docs/實驗結果與分析.md#4-如何判斷還能改善多少) |

## 一張圖看結果

![封路後的公車路線、站序、乘客步行與每日三項成本](results/route.png)

這是 5 公里見方的合成城市，100 名乘客分布在 31 個住處。假設 A 是既有免費上車站，B 只能下車，所有人走到步行時間最短的可上車站，再搭車到 B。題目未指定站數上限，主案例假設最多設 8 個中繼站，允許少設或不設。公車不能穿越封閉路段，行人可依自己的路網通行。紫色叉號標示額外封閉的位置，數字是停靠順序。

| 同一批乘客，最多 8 站 | 車程（公里） | 平均步行（分鐘） | 每日總成本 |
|---|---:|---:|---:|
| 先定最短路線，再選站 | 5.17 | 7.47 | 62,392.67 |
| 先依設站及步行成本選站，再排順序 | 16.70 | 3.95 | 69,160.59 |
| **聯合搜尋** | **7.19** | **5.93** | **58,159.14** |

聯合搜尋在這一題比兩種分步法分別降低約 **6.79%** 與 **15.91%** 的每日成本。以未四捨五入的數值計算，證書給出的下界是 57,510.218394，最多還可省現有成本的 **1.12%**。尚未證明這張大圖達全域最佳。成本單位與權重來自合成情境，不能當作實際票價、政府經費或其他城市的預測。

## 先驗證已附的結果

從專案根目錄執行。建議 Python 3.12、64 位元。所需資料都隨專案附上，安裝 Python 套件後即可離線核對。以下採用 Windows PowerShell，若已有 Python 3.12 可用 `python` 代替 `py -3.12`。

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py run.py audit
```

`audit` 不需要 C++ 編譯器。它會讀取 [原始路網](examples/city/instance.json)、[15 份解與證書](results/) 及 [成本表](results/costs.csv)，重建每個情境，逐段核對路線、站序、最近站和成本，再重做縮小問題的完整列舉，並重驗主方案的上下界。成功時最後一行為 `All routes, assignments and table values verified.`

## 建置與求解

C++17 編譯器、CMake 3.19 以上及 Ninja 須在 PATH。Windows 以 MinGW g++ 13.2 驗證。若使用 MSVC，請從已載入開發環境的終端機執行。

```powershell
cmake -P cpp/build.cmake
& $py run.py solve
& $py run.py verify
& $py -m pytest
```

`solve` 以 C++ 搜尋，Python 獨立檢查通過後，將實際路網、解檔與地圖寫入 `out/plan/`。`verify` 會再從該資料夾讀檔重算。預設不覆蓋隨附資料。測試若未先編譯，依賴 C++ 執行檔的案例會跳過。

在 Linux 或 macOS 可使用下列等價指令，C++ 編譯器須支援 C++17 檔案系統。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cmake -P cpp/build.cmake
.venv/bin/python run.py audit
.venv/bin/python run.py solve
.venv/bin/python run.py verify
.venv/bin/python -m pytest
```

### 改變規劃條件

```powershell
& $py run.py solve --k 0 --out out/all-at-a
& $py run.py solve --k 8 --fixed 2400 --out out/high-fee
& $py run.py solve --beta 9.6 --gamma 1 --out out/high-mileage
& $py run.py solve --close none --out out/open
& $py run.py solve --close 17460 --method route_first --out out/direct
& $py run.py verify out/direct
```

`--fixed` 設定平地每站的每日費用 $F$（預設 600）。本案例的坡度加成也按 $F$ 的比例計算，兩項相加後逐站取到小數點後兩位。例如坡度 4% 時，`--fixed 600` 的站費是 720，`--fixed 2400` 則是 2,880。`--fixed 0` 會同時免除固定費與坡度加成，行駛和步行仍照常計費。

`--close` 預設取最短路徑陣列中間的路段，雙向封閉。可指定一個公車弧編號或 `none`；原有路寬、坡度及轉向限制始終有效。`--method` 可選 `joint`、`route_first` 或 `stops_first`。最後一種採精確重排，限實際選取不超過 15 站。`--iterations` 控制大題擾動次數，預設 100，`--seed` 預設 0。小題若已改用列舉，迭代數不適用。

### 重做實驗

```powershell
& $py run.py study
& $py run.py audit --results out/study
& $py run.py generate --world 201 --out out/city
& $py run.py solve --city out/city --out out/regenerated
```

`study` 從隨附原始路網重跑比較與圖表，寫入 `out/study/`。`generate` 另從種子產生路網，已有隨附路網即可略過這一步。若要重新搜尋主方案的下界，可額外執行以下兩行。限時只控制找證書的階段，前處理和驗證另計。不同機器產生的下界可能不同。

```powershell
& $py run.py bound --seconds 120 --out out/bound.json
& $py run.py audit --certificate out/bound.json
```

## 程式導覽

| 檔案 | 用途 |
|---|---|
| [run.py](run.py) | 題目二入口。`python run.py --help` 可看所有子命令 |
| [planning.py](python/busopt/planning.py) | 每日計價、A 與 B 的上車規則、路段封閉及正式情境檢查 |
| [network.py](python/busopt/network.py)、[abstraction.py](python/busopt/abstraction.py) | 有向路網、轉向表、資料檢查、合成路網抽取 |
| [metrics.cpp](cpp/src/metrics.cpp)、[search.cpp](cpp/src/search.cpp) | 路徑與指派成本、選站、局部改善、擾動與重排 |
| [experiment.py](python/busopt/experiment.py)、[figures.py](python/busopt/figures.py) | 分步法、同一情境重算、成本表與圖 |
| [verify.py](python/busopt/verify.py)、[certificate.py](python/busopt/certificate.py) | 在原始圖上獨立核對可行解及上下界 |
| [tests/](tests/) | 正式規則、邊界案例、通用路網、證書與資料讀寫測試 |

通用資料層也支援其他假設，例如剛好 K 站或允許步行直達 B，供反例與單元測試使用。題目二以 `run.py` 的情境檢查為準。
