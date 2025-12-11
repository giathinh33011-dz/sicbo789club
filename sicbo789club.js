import fastify from "fastify";
import cors from "@fastify/cors";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import fetch from "node-fetch";

// --- CẤU HÌNH NÂNG CAO ---
const port = 3000;
const api_url = "https://api.xeuigogo.info/v2/history/getLastResult?gameId=ktrng_3986&size=200&tableId=39861215743193&curPage=1";

// --- GLOBAL STATE ---
let txh_history = [];
let current_session_id = null;
let fetch_interval = null;

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// --- UTILITIES NÂNG CAO ---
function parse_lines(data) {
    if (!data || !data.data || !Array.isArray(data.data.resultList)) return [];
    
    const sorted_list = data.data.resultList.sort((a, b) => {
        const id_a = parseInt(a.gameNum.slice(1));
        const id_b = parseInt(b.gameNum.slice(1));
        return id_b - id_a;
    });

    const arr = sorted_list.map(item => {
        const total = item.score;
        let tx;
        let result_truyen_thong;
        
        if (total >= 4 && total <= 10) {
            tx = 'X';
            result_truyen_thong = "XIU";
        } else if (total >= 11 && total <= 17) {
            tx = 'T';
            result_truyen_thong = "TAI";
        } else if (total === 3 || total === 18) {
            tx = 'B';
            result_truyen_thong = "BAO";
        } else {
            tx = 'N';
            result_truyen_thong = "UNKNOWN";
        }

        return {
            session: parseInt(item.gameNum.slice(1)),
            dice: item.facesList,
            total: total,
            result: result_truyen_thong,
            tx: tx
        };
    });

    return arr.sort((a, b) => a.session - b.session);
}

function last_n(arr, n) {
    return arr.slice(Math.max(0, arr.length - n));
}

function majority(obj) {
    let max_k = null,
        max_v = -Infinity;
    for (const k in obj)
        if (obj[k] > max_v) {
            max_v = obj[k];
            max_k = k;
        }
    return {
        key: max_k,
        val: max_v
    };
}

function sum(nums) {
    return nums.reduce((a, b) => a + b, 0);
}

function avg(nums) {
    return nums.length ? sum(nums) / nums.length : 0;
}

function entropy(arr) {
    if (!arr.length) return 0;
    const freq = arr.reduce((a, v) => {
        a[v] = (a[v] || 0) + 1;
        return a;
    }, {});
    const n = arr.length;
    let e = 0;
    for (const k in freq) {
        const p = freq[k] / n;
        e -= p * Math.log2(p);
    }
    return e;
}

function similarity(a, b) {
    if (a.length !== b.length) return 0;
    let m = 0;
    for (let i = 0; i < a.length; i++)
        if (a[i] === b[i]) m++;
    return m / a.length;
}

function extract_features(history) {
    const tx_filtered = history.filter(h => h.tx !== 'B');
    const tx = tx_filtered.map(h => h.tx);
    const totals = tx_filtered.map(h => h.total);
    const features = {
        tx,
        totals,
        freq: tx.reduce((a, v) => {
            a[v] = (a[v] || 0) + 1;
            return a;
        }, {})
    };

    let runs = [],
        cur = tx[0],
        len = 1;
    for (let i = 1; i < tx.length; i++) {
        if (tx[i] === cur) len++;
        else {
            runs.push({
                val: cur,
                len
            });
            cur = tx[i];
            len = 1;
        }
    }
    if (tx.length) runs.push({
        val: cur,
        len
    });
    features.runs = runs;
    features.max_run = runs.reduce((m, r) => Math.max(m, r.len), 0) || 0;

    features.mean_total = avg(totals);
    features.std_total = Math.sqrt(avg(totals.map(t => Math.pow(t - features.mean_total, 2))));
    features.entropy = entropy(tx);
    
    const recent_tx = tx.slice(-15);
    const t_count = recent_tx.filter(x => x === 'T').length;
    const x_count = recent_tx.filter(x => x === 'X').length;
    features.trend = t_count > x_count ? 'T' : (x_count > t_count ? 'X' : 'N');
    features.trend_strength = Math.abs(t_count - x_count) / 15;
    
    if (totals.length >= 25) {
        const recent_totals = totals.slice(-25);
        const avg_total = avg(recent_totals);
        const variance = avg(recent_totals.map(t => Math.pow(t - avg_total, 2)));
        features.volatility = Math.sqrt(variance);
    } else {
        features.volatility = 0;
    }

    return features;
}

// --- THUẬT TOÁN AI TÀI/XỈU NÂNG CAO (ANALYSIS & DEEP LEARNING) ---

// 1. DEEP LEARNING NEO PATTERN (PHÂN TÍCH SÂU)
function algo_deep_neo_pattern(history) {
    const features = extract_features(history);
    const tx = features.tx;
    const len = tx.length;
    
    if (len < 40) return null;
    
    // PHÂN TÍCH ĐA TẦNG PATTERN
    const pattern_layers = [
        { length: 3, threshold: 0.8 },
        { length: 5, threshold: 0.75 },
        { length: 7, threshold: 0.7 },
        { length: 9, threshold: 0.65 }
    ];
    
    let layer_predictions = [];
    let layer_weights = [];
    
    for (const layer of pattern_layers) {
        if (len < layer.length * 2) continue;
        
        const target_pattern = tx.slice(-layer.length).join('');
        let t_score = 0, x_score = 0;
        let total_matches = 0;
        
        for (let i = 0; i <= len - layer.length - 1; i++) {
            const history_pattern = tx.slice(i, i + layer.length).join('');
            const sim_score = similarity(history_pattern, target_pattern);
            
            if (sim_score >= layer.threshold) {
                const next_val = tx[i + layer.length];
                const time_weight = Math.exp(-(len - i) / 60);
                const weight = sim_score * time_weight;
                
                if (next_val === 'T') t_score += weight;
                else x_score += weight;
                total_matches++;
            }
        }
        
        if (total_matches >= 3) {
            const pred = t_score > x_score ? 'T' : 'X';
            const confidence = Math.abs(t_score - x_score) / Math.max(t_score + x_score, 1);
            layer_predictions.push(pred);
            layer_weights.push(confidence * (layer.length / 10)); // Trọng số theo độ dài pattern
        }
    }
    
    if (layer_predictions.length === 0) return null;
    
    // KẾT HỢP ĐA TẦNG
    const weighted_votes = { 'T': 0, 'X': 0 };
    for (let i = 0; i < layer_predictions.length; i++) {
        weighted_votes[layer_predictions[i]] += layer_weights[i];
    }
    
    if (weighted_votes['T'] !== weighted_votes['X']) {
        return weighted_votes['T'] > weighted_votes['X'] ? 'T' : 'X';
    }
    
    return null;
}

// 2. NEURAL NETWORK SIMULATION (MÔ PHỎNG DEEP LEARNING)
function algo_neural_deep_simulation(history) {
    const features = extract_features(history);
    
    if (features.tx.length < 30) return null;
    
    // MÔ PHỎNG NEURAL NETWORK VỚI 3 LỚP ẨN
    const recent_pattern = features.tx.slice(-12).map(v => v === 'T' ? 1 : -1);
    const recent_totals = features.totals.slice(-12);
    
    // LỚP 1: PHÂN TÍCH PATTERN
    let pattern_score = 0;
    for (let i = 0; i < recent_pattern.length - 2; i++) {
        const sub_pattern = recent_pattern.slice(i, i + 3);
        const weight = 1.0 / (i + 1);
        pattern_score += (sub_pattern[0] + sub_pattern[1] + sub_pattern[2]) * weight;
    }
    pattern_score /= Math.max(1, recent_pattern.length - 2);
    
    // LỚP 2: PHÂN TÍCH TOTAL
    const avg_total = avg(recent_totals);
    const total_score = avg_total > 10.5 ? 1 : -1;
    const total_variance = Math.sqrt(avg(recent_totals.map(t => Math.pow(t - avg_total, 2))));
    const stability_score = total_variance < 3 ? 1 : -1;
    
    // LỚP 3: PHÂN TÍCH TREND & RUNS
    let trend_score = 0;
    if (features.runs.length >= 3) {
        const last_runs = features.runs.slice(-3);
        const avg_run_length = avg(last_runs.map(r => r.len));
        
        if (avg_run_length > 2) {
            const last_run_val = last_runs[last_runs.length - 1].val;
            trend_score = last_run_val === 'T' ? -1 : 1; // Xu hướng đảo chiều sau cầu dài
        } else {
            trend_score = features.trend === 'T' ? 1 : -1;
        }
    }
    
    // KẾT HỢP ĐA TẦNG VỚI TRỌNG SỐ
    const final_score = 
        (pattern_score * 0.35) + 
        (total_score * 0.25) + 
        (stability_score * 0.15) + 
        (trend_score * 0.25);
    
    if (Math.abs(final_score) > 0.2) {
        return final_score > 0 ? 'T' : 'X';
    }
    
    return null;
}

// 3. ADVANCED FREQUENCY ANALYSIS (PHÂN TÍCH TẦN SUẤT NÂNG CAO)
function algo_advanced_frequency_analysis(history) {
    const features = extract_features(history);
    const freq = features.freq;
    const total_count = (freq['T'] || 0) + (freq['X'] || 0);
    
    if (total_count < 20) return null;
    
    // PHÂN TÍCH TẦN SUẤT THEO CỬA SỘT THỜI GIAN
    const window_sizes = [10, 20, 30, 50];
    let window_predictions = [];
    
    for (const window_size of window_sizes) {
        if (features.tx.length < window_size) continue;
        
        const recent_tx = features.tx.slice(-window_size);
        const t_count = recent_tx.filter(x => x === 'T').length;
        const x_count = recent_tx.filter(x => x === 'X').length;
        
        const ratio = Math.abs(t_count - x_count) / window_size;
        if (ratio > 0.3) {
            const pred = t_count > x_count ? 'X' : 'T'; // Ngược lại để cân bằng
            const confidence = ratio;
            window_predictions.push({ pred, confidence });
        }
    }
    
    if (window_predictions.length === 0) return null;
    
    // KẾT HỢP CÁC CỬA SỔ
    const weighted_votes = { 'T': 0, 'X': 0 };
    for (const wp of window_predictions) {
        weighted_votes[wp.pred] += wp.confidence;
    }
    
    return weighted_votes['T'] > weighted_votes['X'] ? 'T' : 'X';
}

// 4. MARKOV CHAIN DEEP ANALYSIS
function algo_markov_deep_analysis(history) {
    const features = extract_features(history);
    const tx = features.tx;
    
    if (tx.length < 50) return null;
    
    // SỬ DỤNG MARKOV BẬC CAO VỚI ĐA CHIỀU
    const markov_orders = [2, 3, 4, 5];
    let order_predictions = [];
    
    for (const order of markov_orders) {
        if (tx.length < order + 10) continue;
        
        const transitions = {};
        // XÂY DỰNG MA TRẬN CHUYỂN TRẠNG THÁI
        for (let i = 0; i <= tx.length - order - 1; i++) {
            const key = tx.slice(i, i + order).join('');
            const next = tx[i + order];
            if (!transitions[key]) transitions[key] = { T: 0, X: 0 };
            transitions[key][next]++;
        }
        
        const last_key = tx.slice(-order).join('');
        const counts = transitions[last_key];
        
        if (counts && (counts.T + counts.X) >= 3) {
            const total = counts.T + counts.X;
            const pred = counts.T > counts.X ? 'T' : 'X';
            const confidence = Math.abs(counts.T - counts.X) / total;
            order_predictions.push({ pred, confidence, order });
        }
    }
    
    if (order_predictions.length === 0) return null;
    
    // KẾT HỢP ĐA BẬC VỚI TRỌNG SỐ THEO ĐỘ TIN CẬY
    const weighted_votes = { 'T': 0, 'X': 0 };
    for (const op of order_predictions) {
        const weight = op.confidence * (op.order / 5); // Bậc cao hơn có trọng số cao hơn
        weighted_votes[op.pred] += weight;
    }
    
    if (weighted_votes['T'] !== weighted_votes['X']) {
        return weighted_votes['T'] > weighted_votes['X'] ? 'T' : 'X';
    }
    
    return null;
}

// 5. BREAK POINT DETECTION (PHÁT HIỆN ĐIỂM GÃY CẦU)
function algo_smart_break_detection(history) {
    const features = extract_features(history);
    const runs = features.runs;
    
    if (runs.length < 5) return null;
    
    const last_run = runs.at(-1);
    const run_history = runs.slice(0, -1);
    
    // PHÂN TÍCH LỊCH SỬ CẦU
    const similar_runs = run_history.filter(r => 
        r.val === last_run.val && Math.abs(r.len - last_run.len) <= 2
    );
    
    if (similar_runs.length >= 2) {
        // TÍNH ĐỘ DÀI TRUNG BÌNH KHI GÃY CẦU
        const break_points = [];
        for (let i = 0; i < run_history.length; i++) {
            if (run_history[i].val === last_run.val) {
                for (let j = i + 1; j < run_history.length; j++) {
                    if (run_history[j].val !== last_run.val) {
                        break_points.push(run_history[i].len);
                        break;
                    }
                }
            }
        }
        
        if (break_points.length > 0) {
            const avg_break_length = avg(break_points);
            const std_break = Math.sqrt(avg(break_points.map(b => Math.pow(b - avg_break_length, 2))));
            
            // KIỂM TRA NẾU CẦU HIỆN TẠI ĐÃ ĐẾN ĐIỂM GÃY
            if (last_run.len >= (avg_break_length - std_break)) {
                const break_probability = Math.min(0.9, 
                    0.5 + ((last_run.len - (avg_break_length - std_break)) * 0.1)
                );
                
                if (Math.random() < break_probability) {
                    return last_run.val === 'T' ? 'X' : 'T';
                }
            }
        }
    }
    
    // PHÁT HIỆN PATTERN ĐẶC BIỆT
    if (runs.length >= 4) {
        const last_four = runs.slice(-4);
        const pattern = last_four.map(r => r.len).join('-');
        
        const known_patterns = {
            '1-1-1-1': { prediction: 'T', confidence: 0.7 },
            '2-2-2-2': { prediction: 'X', confidence: 0.65 },
            '1-2-1-2': { prediction: last_four[3].val === 'T' ? 'X' : 'T', confidence: 0.6 }
        };
        
        if (known_patterns[pattern]) {
            const pattern_info = known_patterns[pattern];
            if (Math.random() < pattern_info.confidence) {
                return pattern_info.prediction;
            }
        }
    }
    
    return null;
}

// 6. AI ENSEMBLE SUPER PREDICTOR (KẾT HỢP SIÊU TRÍ TUỆ)
function algo_ai_super_ensemble(history) {
    const features = extract_features(history);
    
    if (features.tx.length < 60) return null;
    
    // CHẠY TẤT CẢ THUẬT TOÁN CON
    const algorithms = [
        { name: 'neo_pattern', fn: algo_deep_neo_pattern, weight: 1.4 },
        { name: 'neural', fn: algo_neural_deep_simulation, weight: 1.5 },
        { name: 'frequency', fn: algo_advanced_frequency_analysis, weight: 1.2 },
        { name: 'markov', fn: algo_markov_deep_analysis, weight: 1.3 },
        { name: 'break', fn: algo_smart_break_detection, weight: 1.6 }
    ];
    
    let predictions = { 'T': 0, 'X': 0 };
    let total_weight = 0;
    let algorithm_details = [];
    
    for (const algo of algorithms) {
        const pred = algo.fn(history);
        if (pred) {
            // ĐIỀU CHỈNH TRỌNG SỐ THEO ĐIỀU KIỆN
            let adjusted_weight = algo.weight;
            
            if (features.entropy < 0.6 && algo.name === 'neo_pattern') {
                adjusted_weight *= 1.3; // Pattern rõ ràng
            }
            if (features.volatility > 3.5 && algo.name === 'break') {
                adjusted_weight *= 1.4; // Thị trường biến động
            }
            if (features.trend_strength > 0.6 && algo.name === 'frequency') {
                adjusted_weight *= 1.2; // Xu hướng mạnh
            }
            
            predictions[pred] += adjusted_weight;
            total_weight += adjusted_weight;
            
            algorithm_details.push({
                algorithm: algo.name,
                prediction: pred,
                weight: adjusted_weight
            });
        }
    }
    
    if (total_weight === 0) return null;
    
    // TÍNH ĐỘ TIN CẬY
    const confidence = Math.abs(predictions['T'] - predictions['X']) / total_weight;
    
    if (confidence > 0.2) { // Ngưỡng tin cậy tối thiểu
        return predictions['T'] > predictions['X'] ? 'T' : 'X';
    }
    
    return null;
}

// --- THUẬT TOÁN DỰ ĐOÁN 3 VỊ SIÊU ĐA DẠNG VÀ CHÍNH XÁC ---
function algo_ultimate_score_prediction(history, tx_prediction) {
    const xiu_scores = [4, 5, 6, 7, 8, 9, 10];
    const tai_scores = [11, 12, 13, 14, 15, 16, 17];
    const available_scores = tx_prediction === 'T' ? tai_scores : xiu_scores;
    
    if (available_scores.length < 3 || history.length < 30) {
        // FALLBACK: CHỌN 3 ĐIỂM ĐA DẠNG NHẤT
        const mid = Math.floor(available_scores.length / 2);
        return [
            available_scores[0], // Điểm nhỏ nhất
            available_scores[mid], // Điểm giữa
            available_scores[available_scores.length - 1] // Điểm lớn nhất
        ].sort((a, b) => a - b);
    }
    
    const recent_history = last_n(history, 150);
    const filtered_history = recent_history.filter(h => h.tx !== 'B');
    
    // PHÂN TÍCH ĐA CHIỀU
    const analysis_layers = [];
    
    // LỚP 1: PHÂN TÍCH TẦN SUẤT CÓ TRỌNG SỐ THỜI GIAN
    let frequency_weights = {};
    for (let i = filtered_history.length - 1; i >= 0; i--) {
        const record = filtered_history[i];
        if (record.tx !== tx_prediction) continue;
        
        const age = filtered_history.length - 1 - i;
        const time_decay = Math.exp(-age / 30);
        frequency_weights[record.total] = (frequency_weights[record.total] || 0) + time_decay;
    }
    
    // LỚP 2: PHÂN TÍCH PATTERN CHUỖI
    let pattern_weights = {};
    if (filtered_history.length >= 5) {
        for (let i = 3; i < filtered_history.length; i++) {
            const pattern = [
                filtered_history[i-3]?.total,
                filtered_history[i-2]?.total,
                filtered_history[i-1]?.total
            ];
            const next_score = filtered_history[i].total;
            
            if (filtered_history[i-1]?.tx === tx_prediction && 
                available_scores.includes(next_score)) {
                const pattern_key = pattern.join('-');
                const age = filtered_history.length - i;
                const decay = Math.exp(-age / 40);
                
                pattern_weights[pattern_key] = pattern_weights[pattern_key] || {};
                pattern_weights[pattern_key][next_score] = 
                    (pattern_weights[pattern_key][next_score] || 0) + decay;
            }
        }
    }
    
    // LỚP 3: PHÂN TÍCH XU HƯỚNG
    let trend_analysis = {};
    if (filtered_history.length >= 10) {
        const recent_totals = filtered_history
            .filter(h => h.tx === tx_prediction)
            .map(h => h.total)
            .slice(-10);
        
        if (recent_totals.length >= 3) {
            const avg_recent = avg(recent_totals);
            const trend = recent_totals[recent_totals.length - 1] > recent_totals[0] ? 'up' : 'down';
            
            for (const score of available_scores) {
                if (trend === 'up' && score > avg_recent) {
                    trend_analysis[score] = (trend_analysis[score] || 0) + 0.5;
                } else if (trend === 'down' && score < avg_recent) {
                    trend_analysis[score] = (trend_analysis[score] || 0) + 0.5;
                }
            }
        }
    }
    
    // LỚP 4: PHÂN TÍCH KHOẢNG CÁCH VÀ ĐA DẠNG
    let diversity_scores = {};
    const last_two_scores = filtered_history
        .filter(h => h.tx === tx_prediction)
        .map(h => h.total)
        .slice(-2);
    
    for (const score of available_scores) {
        let diversity_score = 1.0;
        
        // KHÔNG LẶP LẠI 2 SỐ GẦN NHẤT
        if (last_two_scores.includes(score)) {
            diversity_score *= 0.7;
        }
        
        // ƯU TIÊN KHOẢNG CÁCH ĐỀU
        const all_scores = available_scores.sort((a, b) => a - b);
        const score_index = all_scores.indexOf(score);
        const position_ratio = score_index / (all_scores.length - 1);
        
        if (position_ratio < 0.33 || position_ratio > 0.67) {
            diversity_score *= 1.2; // Ưu tiên điểm ở hai đầu
        } else {
            diversity_score *= 0.9; // Giảm ưu tiên điểm ở giữa
        }
        
        diversity_scores[score] = diversity_score;
    }
    
    // TỔNG HỢP TẤT CẢ PHÂN TÍCH
    let final_scores = [];
    let score_probabilities = {};
    
    for (const score of available_scores) {
        let total_prob = 0;
        
        // CÂN NẶNG CÁC YẾU TỐ
        const freq_weight = frequency_weights[score] || 0.1;
        const pattern_weight = get_pattern_weight(score, pattern_weights, filtered_history);
        const trend_weight = trend_analysis[score] || 0;
        const diversity_weight = diversity_scores[score] || 1.0;
        
        total_prob = 
            (freq_weight * 0.4) + 
            (pattern_weight * 0.3) + 
            (trend_weight * 0.2) + 
            (diversity_weight * 0.1);
        
        score_probabilities[score] = total_prob;
    }
    
    // CHIẾN LƯỢC CHỌN 3 VỊ ĐA DẠNG
    const selected_scores = select_diverse_scores(score_probabilities, available_scores);
    
    // SẮP XẾP TĂNG DẦN
    return selected_scores.sort((a, b) => a - b);
}

// HÀM HỖ TRỢ: LẤY TRỌNG SỐ PATTERN
function get_pattern_weight(score, pattern_weights, history) {
    if (history.length < 4) return 0;
    
    const last_three = history.slice(-3).map(h => h.total);
    const pattern_key = last_three.join('-');
    
    if (pattern_weights[pattern_key] && pattern_weights[pattern_key][score]) {
        return pattern_weights[pattern_key][score];
    }
    
    // TÌM PATTERN TƯƠNG TỰ
    let similar_pattern_score = 0;
    for (const [pattern, scores] of Object.entries(pattern_weights)) {
        const pattern_scores = pattern.split('-').map(Number);
        const similarity = calculate_pattern_similarity(last_three, pattern_scores);
        
        if (similarity > 0.7 && scores[score]) {
            similar_pattern_score = Math.max(similar_pattern_score, scores[score] * similarity);
        }
    }
    
    return similar_pattern_score;
}

// HÀM HỖ TRỢ: TÍNH ĐỘ TƯƠNG ĐỒNG PATTERN
function calculate_pattern_similarity(pattern1, pattern2) {
    if (pattern1.length !== pattern2.length) return 0;
    
    let matches = 0;
    for (let i = 0; i < pattern1.length; i++) {
        const diff = Math.abs(pattern1[i] - pattern2[i]);
        if (diff <= 2) matches++; // Cho phép sai số 2 điểm
    }
    
    return matches / pattern1.length;
}

// HÀM HỖ TRỢ: CHỌN 3 ĐIỂM ĐA DẠNG
function select_diverse_scores(probabilities, all_scores) {
    const sorted_scores = [...all_scores].sort((a, b) => probabilities[b] - probabilities[a]);
    let selected = [];
    let remaining = [...sorted_scores];
    
    // ĐIỂM 1: XÁC SUẤT CAO NHẤT
    if (remaining.length > 0) {
        selected.push(remaining[0]);
        remaining = remaining.filter(s => s !== remaining[0]);
    }
    
    // ĐIỂM 2: XÁC SUẤT CAO VÀ CÁCH XA ĐIỂM 1
    if (remaining.length > 0 && selected.length === 1) {
        let best_score = null;
        let best_value = -1;
        
        for (const score of remaining) {
            const prob = probabilities[score] || 0;
            const distance = Math.abs(score - selected[0]);
            const diversity_bonus = distance / 10; // Khuyến khích khoảng cách
            const score_value = prob * (1 + diversity_bonus);
            
            if (score_value > best_value) {
                best_value = score_value;
                best_score = score;
            }
        }
        
        if (best_score !== null) {
            selected.push(best_score);
            remaining = remaining.filter(s => s !== best_score);
        }
    }
    
    // ĐIỂM 3: ĐẢM BẢO ĐA DẠNG TOÀN DIỆN
    if (remaining.length > 0 && selected.length === 2) {
        const selected_sorted = [...selected].sort((a, b) => a - b);
        const min_selected = selected_sorted[0];
        const max_selected = selected_sorted[1];
        const range = max_selected - min_selected;
        
        let best_score = null;
        let best_diversity = -1;
        
        for (const score of remaining) {
            // TÍNH ĐỘ ĐA DẠNG
            let diversity_score = 0;
            
            // KIỂM TRA XEM ĐIỂM CÓ NẰM NGOÀI KHOẢNG HIỆN TẠI KHÔNG
            if (score < min_selected || score > max_selected) {
                diversity_score += 1.0;
            }
            
            // KIỂM TRA KHOẢNG CÁCH ĐẾN CÁC ĐIỂM ĐÃ CHỌN
            const min_distance = Math.min(
                Math.abs(score - selected[0]),
                Math.abs(score - selected[1])
            );
            diversity_score += min_distance / 10;
            
            // ƯU TIÊN ĐIỂM CÓ XÁC SUẤT TRUNG BÌNH
            const prob = probabilities[score] || 0;
            const prob_score = 1 - Math.abs(prob - 0.5); // Ưu tiên xác suất ~0.5
            
            const final_score = (diversity_score * 0.7) + (prob_score * 0.3);
            
            if (final_score > best_diversity) {
                best_diversity = final_score;
                best_score = score;
            }
        }
        
        if (best_score !== null) {
            selected.push(best_score);
        } else if (remaining.length > 0) {
            // FALLBACK: CHỌN ĐIỂM CÓ XÁC SUẤT CAO NHẤT CÒN LẠI
            selected.push(remaining[0]);
        }
    }
    
    // ĐẢM BẢO LUÔN CÓ 3 ĐIỂM
    while (selected.length < 3 && all_scores.length > 0) {
        const missing = 3 - selected.length;
        const candidates = all_scores
            .filter(s => !selected.includes(s))
            .slice(0, missing);
        selected.push(...candidates);
    }
    
    return selected.slice(0, 3);
}

// --- DANH SÁCH THUẬT TOÁN TỐI ƯU ---
const ultimate_algorithms = [{
    id: 'deep_neo_pattern',
    fn: algo_deep_neo_pattern,
    base_weight: 1.5
}, {
    id: 'neural_deep_sim',
    fn: algo_neural_deep_simulation,
    base_weight: 1.6
}, {
    id: 'advanced_frequency',
    fn: algo_advanced_frequency_analysis,
    base_weight: 1.3
}, {
    id: 'markov_deep',
    fn: algo_markov_deep_analysis,
    base_weight: 1.4
}, {
    id: 'smart_break',
    fn: algo_smart_break_detection,
    base_weight: 1.7
}, {
    id: 'ai_super_ensemble',
    fn: algo_ai_super_ensemble,
    base_weight: 1.8
}];

// --- LỚP ENSEMBLE AI HỌC MÁY NÂNG CAO ---
class UltimateEnsemble {
    constructor(algorithms, opts = {}) {
        this.algs = algorithms;
        this.weights = {};
        this.performance = {};
        this.ema_alpha = opts.ema_alpha ?? 0.12;
        this.min_weight = opts.min_weight ?? 0.05;
        this.history_window = opts.history_window ?? 350;
        
        for (const a of algorithms) {
            this.weights[a.id] = a.base_weight || 1.0;
            this.performance[a.id] = {
                correct: 0,
                total: 0,
                recent: [],
                accuracy: 0.5,
                streak: 0,
                max_streak: 0
            };
        }
        
        this.global_stats = {
            total: 0,
            correct: 0,
            recent_accuracy: [],
            current_streak: 0,
            best_streak: 0
        };
    }
    
    fit_initial(history) {
        const window = last_n(history.filter(h => h.tx !== 'B'), this.history_window);
        if (window.length < 25) return;
        
        console.log(`🤖 AI đang học từ ${window.length} phiên lịch sử...`);
        
        for (let i = 15; i < window.length; i++) {
            const prefix = window.slice(0, i);
            const actual = window[i].tx;
            
            for (const a of this.algs) {
                const pred = a.fn(prefix);
                if (pred) {
                    this.update_algorithm_performance(a.id, pred === actual, i);
                }
            }
        }
        
        this.calculate_initial_weights();
        console.log(`✅ Huấn luyện AI hoàn tất.`);
    }
    
    update_algorithm_performance(algo_id, is_correct, iteration) {
        const perf = this.performance[algo_id];
        
        perf.correct += is_correct ? 1 : 0;
        perf.total++;
        
        // CẬP NHẬT STREAK
        if (is_correct) {
            perf.streak = perf.streak > 0 ? perf.streak + 1 : 1;
        } else {
            perf.streak = perf.streak < 0 ? perf.streak - 1 : -1;
        }
        
        perf.max_streak = Math.max(perf.max_streak, Math.abs(perf.streak));
        
        // LƯU KẾT QUẢ GẦN ĐÂY
        perf.recent.push(is_correct ? 1 : 0);
        if (perf.recent.length > 50) perf.recent.shift();
        
        // TÍNH ĐỘ CHÍNH XÁC GẦN ĐÂY
        if (perf.recent.length > 0) {
            perf.accuracy = perf.recent.reduce((a, b) => a + b, 0) / perf.recent.length;
        }
    }
    
    calculate_initial_weights() {
        let total_weight = 0;
        
        for (const a of this.algs) {
            const perf = this.performance[a.id];
            if (perf.total > 0) {
                const accuracy = perf.correct / perf.total;
                const recent_accuracy = perf.accuracy;
                const streak_bonus = 1 + (Math.min(perf.max_streak, 10) * 0.05);
                
                // KẾT HỢP ĐỘ CHÍNH XÁC TỔNG + GẦN ĐÂY + STREAK
                const combined_score = (accuracy * 0.4) + (recent_accuracy * 0.5) + (streak_bonus * 0.1);
                
                this.weights[a.id] = Math.max(this.min_weight, combined_score * (a.base_weight || 1.0));
                total_weight += this.weights[a.id];
            }
        }
        
        if (total_weight > 0) {
            for (const id in this.weights) {
                this.weights[id] /= total_weight;
            }
        }
        
        console.log(`⚖️ Trọng số AI đã được tối ưu:`);
        for (const a of this.algs) {
            const perf = this.performance[a.id];
            const acc = perf.total > 0 ? (perf.correct / perf.total * 100).toFixed(1) : '0.0';
            console.log(`   ${a.id}: ${(this.weights[a.id] * 100).toFixed(1)}% (acc: ${acc}%)`);
        }
    }
    
    update_with_outcome(history_prefix, actual_tx) {
        if (actual_tx === 'B') return;
        
        this.global_stats.total++;
        
        // CẬP NHẬT TỪNG THUẬT TOÁN
        for (const a of this.algs) {
            const pred = a.fn(history_prefix);
            if (pred) {
                const is_correct = pred === actual_tx;
                this.update_algorithm_performance(a.id, is_correct, this.global_stats.total);
                
                // ĐIỀU CHỈNH TRỌNG SỐ ONLINE
                const perf = this.performance[a.id];
                const learning_rate = this.ema_alpha * (1 + perf.accuracy);
                
                if (is_correct) {
                    this.weights[a.id] *= (1 + learning_rate * 0.1);
                } else {
                    this.weights[a.id] *= (1 - learning_rate * 0.08);
                }
                
                this.weights[a.id] = Math.max(this.min_weight, this.weights[a.id]);
            }
        }
        
        // CẬP NHẬT THỐNG KÊ TOÀN CỤC
        if (this.current_prediction) {
            const is_global_correct = this.current_prediction.raw_prediction === actual_tx ? 1 : 0;
            this.global_stats.correct += is_global_correct;
            this.global_stats.recent_accuracy.push(is_global_correct);
            
            if (this.global_stats.recent_accuracy.length > 100) {
                this.global_stats.recent_accuracy.shift();
            }
            
            // CẬP NHẬT STREAK TOÀN CỤC
            if (is_global_correct) {
                this.global_stats.current_streak = this.global_stats.current_streak > 0 ? 
                    this.global_stats.current_streak + 1 : 1;
            } else {
                this.global_stats.current_streak = this.global_stats.current_streak < 0 ? 
                    this.global_stats.current_streak - 1 : -1;
            }
            
            this.global_stats.best_streak = Math.max(
                this.global_stats.best_streak, 
                Math.abs(this.global_stats.current_streak)
            );
        }
        
        this.normalize_weights();
    }
    
    normalize_weights() {
        const total = Object.values(this.weights).reduce((a, b) => a + b, 0);
        if (total > 0) {
            for (const id in this.weights) {
                this.weights[id] /= total;
            }
        }
    }
    
    predict(history) {
        const votes = {};
        let total_vote_power = 0;
        let algo_details = [];
        
        for (const a of this.algs) {
            const pred = a.fn(history);
            if (pred) {
                const weight = this.weights[a.id] || this.min_weight;
                const perf = this.performance[a.id];
                const algo_confidence = perf.accuracy || 0.5;
                
                const vote_power = weight * algo_confidence * (1 + Math.min(perf.streak, 5) * 0.05);
                votes[pred] = (votes[pred] || 0) + vote_power;
                total_vote_power += vote_power;
                
                algo_details.push({
                    algorithm: a.id,
                    prediction: pred,
                    weight: weight,
                    confidence: algo_confidence,
                    streak: perf.streak || 0
                });
            }
        }
        
        // FALLBACK NẾU KHÔNG CÓ DỰ ĐOÁN NÀO
        if (Object.keys(votes).length === 0) {
            const fallback = algo_advanced_frequency_analysis(history) || 'T';
            
            return {
                prediction: fallback === 'T' ? 'tài' : 'xỉu',
                confidence: 0.5,
                raw_prediction: fallback,
                score_prediction: algo_ultimate_score_prediction(history, fallback)
            };
        }
        
        const result = majority(votes);
        const best_pred = result.key;
        const vote_ratio = result.val / total_vote_power;
        
        // TÍNH ĐỘ TIN CẬY THỰC
        let real_confidence;
        if (this.global_stats.recent_accuracy.length >= 25) {
            const recent_acc = this.global_stats.recent_accuracy
                .slice(-25)
                .reduce((a, b) => a + b, 0) / 25;
            real_confidence = Math.max(0.51, Math.min(0.95, 
                (vote_ratio * 0.6) + (recent_acc * 0.4)
            ));
        } else {
            const avg_algo_acc = algo_details.reduce((sum, algo) => 
                sum + algo.confidence, 0) / Math.max(1, algo_details.length);
            real_confidence = Math.max(0.51, Math.min(0.95, 
                (vote_ratio * 0.7) + (avg_algo_acc * 0.3)
            ));
        }
        
        const score_prediction = algo_ultimate_score_prediction(history, best_pred);
        
        return {
            prediction: best_pred === 'T' ? 'tài' : 'xỉu',
            confidence: real_confidence,
            raw_prediction: best_pred,
            score_prediction: score_prediction,
            algorithm_count: algo_details.length
        };
    }
    
    get_real_accuracy() {
        if (this.global_stats.recent_accuracy.length === 0) return 0.5;
        
        const recent = this.global_stats.recent_accuracy;
        const window = Math.min(50, recent.length);
        const window_data = recent.slice(-window);
        
        return window_data.reduce((a, b) => a + b, 0) / window;
    }
}

// --- MANAGER CLASS TỐI ƯU ---
class UltimateManager {
    constructor(opts = {}) {
        this.history = [];
        this.ensemble = new UltimateEnsemble(ultimate_algorithms, {
            ema_alpha: opts.ema_alpha ?? 0.12,
            history_window: opts.history_window ?? 350
        });
        this.current_prediction = null;
    }
    
    calculate_initial_stats() {
        const min_start = 20;
        const filtered_history = this.history.filter(h => h.tx !== 'B');
        
        if (filtered_history.length < min_start) return;
        
        for (let i = min_start; i < filtered_history.length; i++) {
            const history_prefix = filtered_history.slice(0, i);
            const actual_tx = filtered_history[i].tx;
            this.ensemble.update_with_outcome(history_prefix, actual_tx);
        }
        
        const accuracy = this.ensemble.get_real_accuracy();
        console.log(`📊 AI đã học xong. Độ chính xác: ${(accuracy * 100).toFixed(1)}%`);
    }
    
    load_initial(lines) {
        this.history = lines;
        this.ensemble.fit_initial(this.history);
        this.calculate_initial_stats();
        this.current_prediction = this.get_prediction();
        
        console.log("📦 Đã tải lịch sử. Hệ thống AI sẵn sàng.");
        const next_session = this.history.at(-1) ? this.history.at(-1).session + 1 : 'n/a';
        const score_pred_str = this.current_prediction.score_prediction.join('-');
        const confidence_percent = (this.current_prediction.confidence * 100).toFixed(0);
        
        console.log(`🔮 Dự đoán phiên ${next_session}: ${this.current_prediction.prediction}`);
        console.log(`   Độ tin cậy: ${confidence_percent}%`);
        console.log(`   3 Vị (tổng điểm): [${score_pred_str}]`);
    }
    
    push_record(record) {
        this.history.push(record);
        
        const prefix = this.history.slice(0, -1).filter(h => h.tx !== 'B');
        if (prefix.length >= 8) {
            this.ensemble.update_with_outcome(prefix, record.tx);
        }
        
        this.current_prediction = this.get_prediction();
        const score_pred_str = this.current_prediction.score_prediction.join('-');
        const confidence_percent = (this.current_prediction.confidence * 100).toFixed(0);
        const real_accuracy = this.ensemble.get_real_accuracy() * 100;
        
        console.log(`\n📥 Phiên ${record.session} → ${record.result.toLowerCase()}`);
        console.log(`🔮 Dự đoán phiên ${record.session + 1}: ${this.current_prediction.prediction}`);
        console.log(`   Độ tin cậy: ${confidence_percent}%`);
        console.log(`   Độ chính xác thực: ${real_accuracy.toFixed(1)}%`);
        console.log(`   3 Vị: [${score_pred_str}]`);
    }
    
    get_prediction() {
        return this.ensemble.predict(this.history);
    }
}

const ultimate_manager = new UltimateManager();

// --- API SERVER VÀ LOGIC TẢI DỮ LIỆU ---

const app = fastify({
    logger: true
});
await app.register(cors, {
    origin: "*"
});

async function fetch_and_process_history() {
    try {
        const response = await fetch(api_url);
        const data = await response.json();
        const new_history = parse_lines(data);
        
        if (new_history.length === 0) {
            console.log("⚠️ Không có dữ liệu từ API.");
            return;
        }

        const last_session_in_history = new_history.at(-1);

        if (!current_session_id) {
            ultimate_manager.load_initial(new_history);
            txh_history = new_history;
            current_session_id = last_session_in_history.session;
            console.log(`✅ Tải ${new_history.length} phiên ban đầu.`);
        } else if (last_session_in_history.session > current_session_id) {
            const new_records = new_history.filter(r => r.session > current_session_id);
            
            for (const record of new_records) {
                ultimate_manager.push_record(record);
                txh_history.push(record);
            }
            
            if (txh_history.length > 250) {
                txh_history = txh_history.slice(txh_history.length - 250);
            }
            
            current_session_id = last_session_in_history.session;
            console.log(`🆕 Cập nhật ${new_records.length} phiên mới.`);
        } else {
            console.log(`🔄 Chưa có phiên mới.`);
        }

    } catch (e) {
        console.error("❌ Lỗi:", e.message);
    }
}

fetch_and_process_history();

clearInterval(fetch_interval);
fetch_interval = setInterval(fetch_and_process_history, 4000);
console.log(`🔄 Đang fetch API mỗi 4 giây.`);

// GET /api/sicbo/789club
app.get("/api/sicbo/789club", async () => {
    const last_result = txh_history.at(-1) || null;
    const current_prediction = ultimate_manager.current_prediction;
    
    const score_pred_str = current_prediction?.score_prediction ? 
        current_prediction.score_prediction.join('-') : 'đang tính toán';
    
    if (!last_result || !current_prediction) {
        return {
            "id": "GiaThinhzZz Sicbo 789 Club AI",
            "phien_truoc": null,
            "xuc_xac1": null,
            "xuc_xac2": null,
            "xuc_xac3": null,
            "tong": null,
            "ket_qua": "đang chờ dữ liệu",
            "phien_hien_tai": current_session_id ? current_session_id + 1 : null,
            "du_doan": "chưa có",
            "du_doan_vi": score_pred_str,
            "do_tin_cay": "0%"
        };
    }

    return {
        "id": "GiaThinhzZz Sicbo 789 Club AI",
        "phien_truoc": last_result.session,
        "xuc_xac1": last_result.dice[0],
        "xuc_xac2": last_result.dice[1],
        "xuc_xac3": last_result.dice[2],
        "tong": last_result.total,
        "ket_qua": last_result.result.toLowerCase(),
        "phien_hien_tai": last_result.session + 1,
        "du_doan": current_prediction.prediction,
        "du_doan_vi": score_pred_str,
        "do_tin_cay": `${(current_prediction.confidence * 100).toFixed(0)}%`
    };
});

// GET /api/sicbo/history
app.get("/api/sicbo/history", async () => {
    if (!txh_history.length) return {
        message: "không có dữ liệu lịch sử."
    };
    
    const reversed_history = [...txh_history].sort((a, b) => b.session - a.session);
    
    return reversed_history.map((i) => ({
        session: i.session,
        dice: i.dice,
        total: i.total,
        result: i.result.toLowerCase(),
        tx_label: i.tx === 'T' ? 'tài' : (i.tx === 'X' ? 'xỉu' : 'bão')
    }));
});

app.get("/", async () => {
    return {
        status: "ok",
        msg: "server chạy thành công 🚀"
    };
});

const start = async () => {
    try {
        await app.listen({
            port: port,
            host: "0.0.0.0"
        });
    } catch (err) {
        const fs = await import("node:fs");
        const log_file = path.join(__dirname, "server-error.log");
        const error_msg = `
================= SERVER ERROR =================
time: ${new Date().toISOString()}
error: ${err.message}
stack: ${err.stack}
=================================================
`;
        console.error(error_msg);
        fs.writeFileSync(log_file, error_msg, {
            encoding: "utf8",
            flag: "a+"
        });
        process.exit(1);
    }

    let public_ip = "0.0.0.0";
    try {
        const res = await fetch("https://ifconfig.me/ip");
        public_ip = (await res.text()).trim();
    } catch (e) {
        console.error("❌ lỗi lấy public ip:", e.message);
    }

    console.log("\n🚀 server đã chạy thành công!");
    console.log(`   ➜ local:   http://localhost:${port}/`);
    console.log(`   ➜ network: http://${public_ip}:${port}/\n`);

    console.log("📌 các api endpoints:");
    console.log(`   ➜ get /api/sicbo/789club   → http://${public_ip}:${port}/api/sicbo/789club`);
    console.log(`   ➜ get /api/sicbo/history   → http://${public_ip}:${port}/api/sicbo/history`);
};

start();