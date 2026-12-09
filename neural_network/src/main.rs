use rand::{RngExt};
use std::error::Error;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::Field;
use std::fs::{self, File};
use std::path::Path;

struct NeuralNetwork {
    // weights between layers
    input: usize,
    hidden: usize,
    output: usize,
    hidden_layer: Vec<f32>,
    output_layer: Vec<f32>,

    // biases
    hid_b: Vec<f32>,
    out_b: Vec<f32>,
}

impl NeuralNetwork {
    fn new(inp: usize, hid: usize, out: usize) -> Self {
        let mut net = Self {
            input: inp,
            hidden: hid,
            output: out,
            hidden_layer: vec![0.0; inp * hid],
            output_layer: vec![0.0; hid * out],
            hid_b: vec![0.0; hid],
            out_b: vec![0.0; out],
        };

        if Path::new("saved_weights.txt").exists() {
            let text = fs::read_to_string("saved_weights.txt").unwrap();

            let loaded_weights: Vec<Vec<f32>> = text
                .lines()
                .map(|line| {
                    line.split_whitespace()
                        .map(|num| num.parse::<f32>().unwrap())
                        .collect()
                })
                .collect();
            net.hidden_layer = loaded_weights[0].clone();
            net.output_layer = loaded_weights[1].clone();
            net.hid_b = loaded_weights[2].clone();
            net.out_b = loaded_weights[3].clone();
            println!("Weights loaded from saved_weights.txt");
        } else {
            Self::fill_array(&mut net.hidden_layer, -0.5, 0.5);
            Self::fill_array(&mut net.output_layer, -0.5, 0.5);
            Self::fill_array(&mut net.hid_b, -0.5, 0.5);
            Self::fill_array(&mut net.out_b, -0.5, 0.5);

            Self::save_weights(&net);
        }



        net
    }

    fn save_weights(&self) {
        let weights: [&Vec<f32>; 4] = [
            &self.hidden_layer,
            &self.output_layer,
            &self.hid_b,
            &self.out_b,
        ];
        let content: String = weights
            .iter()
            .map(|layer| {
                layer.iter().map(|w| w.to_string())
                    .collect::<Vec<String>>().join(" ")
            })
            .collect::<Vec<String>>().join("\n");
        fs::write("saved_weights.txt", content).expect("Weights weren't saved");
    }

    fn fill_array(arr: &mut Vec<f32>, min: f32, max: f32) {
        let mut rng = rand::rng(); // Note: use rand::thread_rng() if on rand < 0.9
        for value in arr.iter_mut() {
            *value = rng.random_range(min..max);
        }
    }
    fn feed_forward(&self, input: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut hidden = vec![0.0; self.hidden];
        for h in 0..self.hidden{
            let mut sum = self.hid_b[h];
            for i in 0..input.len() {
                sum += input[i] * self.hidden_layer[h * self.input + i];
            };
            hidden[h] = sum.max(0.0);
        };

        let mut output = vec![0.0; self.output];
        for o in 0..self.output{
            let mut sum = self.out_b[o];
            for i in 0..self.hidden {
                sum += hidden[i] * self.output_layer[o * hidden.len() + i];
            };
            output[o] = sum;
        };
        (hidden, output)
    }
    fn train(&mut self, sample: &[f32], learning_rate: f32) -> f32 {
        let label = sample[0] as usize;
        let image = &sample[1..];
        let (hidden, output) = self.feed_forward(image);

        let max = output.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = output.iter().map(|z| (z - max).exp()).collect();
        let total: f32 = exps.iter().sum();
        let probs: Vec<f32> = exps.into_iter().map(|e| e / total).collect();

        let cost = -probs[label].max(1e-7).ln();
        let mut out_errors = probs;
        out_errors[label] -= 1.0;

        // --- градиенты выходного слоя ---
        let mut d_out_w = vec![0.0f32; self.output * self.hidden];
        let mut d_out_b = vec![0.0f32; self.output];
        for o in 0..self.output {
            d_out_b[o] = out_errors[o];
            for h in 0..self.hidden {
                d_out_w[o * self.hidden + h] = out_errors[o] * hidden[h];
            }
        }

        // --- ошибка скрытого слоя (+ производная ReLU) ---
        let mut hid_errors = vec![0.0f32; self.hidden];
        for h in 0..self.hidden {
            let mut sum = 0.0;
            for o in 0..self.output {
                sum += out_errors[o] * self.output_layer[o * self.hidden + h];
            }
            hid_errors[h] = if hidden[h] > 0.0 { sum } else { 0.0 };
        }

        // --- градиенты скрытого слоя ---
        let mut d_hid_w = vec![0.0f32; self.hidden * self.input];
        let mut d_hid_b = vec![0.0f32; self.hidden];
        for h in 0..self.hidden {
            d_hid_b[h] = hid_errors[h];
            for i in 0..self.input {
                d_hid_w[h * self.input + i] = hid_errors[h] * image[i];
            }
        }

        // --- обновление весов (последним!) ---
        for (w, g) in self.output_layer.iter_mut().zip(&d_out_w) { *w -= learning_rate * g; }
        for (b, g) in self.out_b.iter_mut().zip(&d_out_b)          { *b -= learning_rate * g; }
        for (w, g) in self.hidden_layer.iter_mut().zip(&d_hid_w)   { *w -= learning_rate * g; }
        for (b, g) in self.hid_b.iter_mut().zip(&d_hid_b)          { *b -= learning_rate * g; }

        cost
    }
}

fn show_prediction(output: &[f32]) {
    let max = output.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = output.iter().map(|z| (z - max).exp()).collect();
    let total: f32 = exps.iter().sum();
    let probs: Vec<f32> = exps.iter().map(|e| e / total).collect();

    let mut chosen = 0usize;
    let mut best = f32::NEG_INFINITY;
    for (digit, &p) in probs.iter().enumerate() {
        if p > best {
            best = p;
            chosen = digit;
        }
    }

    println!("Выбрана цифра: {}", chosen);
    for (digit, &p) in probs.iter().enumerate() {
        let bar = "█".repeat((p * 50.0) as usize);
        let marker = if digit == chosen { "  <-- выбрана" } else { "" };
        println!("  {}: {:>6.2}%  {}{}", digit, p * 100.0, bar, marker);
    }
}

fn read_parquet_file<P: AsRef<Path>>(path: P) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let reader = SerializedFileReader::new(file)?;

    // ----------------------------------------------------------------------------------------
    // fs::create_dir_all("extracted_images")?;
    // for (row_idx, row_result) in reader.get_row_iter(None)?.enumerate() {
    //     let row = row_result?;

    //     for (col_name, field) in row.get_column_iter() {
    //         match field {
    //             Field::Bytes(bytes) => {
    //                 let out_path = format!("extracted_images/img_{}_{}.png", row_idx, col_name);
    //                 fs::write(&out_path, bytes.data())?;
    //             }
    //             Field::Group(sub_row) => {
    //                 for (sub_name, sub_field) in sub_row.get_column_iter() {
    //                     if sub_name == "bytes" {
    //                         if let Field::Bytes(bytes) = sub_field {
    //                             let out_path = format!("extracted_images/img_{}.png", row_idx);
    //                             fs::write(&out_path, bytes.data())?;
    //                         }
    //                     }
    //                 }
    //             }
    //             _ => {}
    //         }
    //     }
    // }
    // ----------------------------------------------------------------------------------------

    let mut datas: Vec<Vec<f32>> = Vec::new();
    for row_result in reader.get_row_iter(None)? {
        let row = row_result?;

        let mut label: Option<f32> = None;
        let mut pixels: Option<Vec<f32>> = None;

        for (col_name, field) in row.get_column_iter() {
            match (col_name.as_str(), field) {
                ("label", Field::Long(val)) => label = Some(*val as f32),
                ("label", Field::Int(val)) => label = Some(*val as f32),
                ("image", Field::Group(sub_row)) => {
                    for (sub_name, sub_field) in sub_row.get_column_iter() {
                        if sub_name == "bytes" {
                            if let Field::Bytes(bytes) = sub_field {
                                let img = image::load_from_memory(bytes.data())?;
                                // to_luma8() для чёрно-белых (1 канал) или to_rgb8() для цветных
                                let norm_pixels: Vec<f32> = img
                                    .to_luma8()
                                    .into_raw()
                                    .into_iter()
                                    .map(|p| p as f32 / 255.0)
                                    .collect();
                                pixels = Some(norm_pixels);
                            }
                        }
                    }
                }
                _ => {}
            }

        }

        if let (Some(lbl), Some(px)) = (label, pixels) {
        let mut data = Vec::with_capacity(1 + px.len());
        data.push(lbl);      // Нулевой элемент: правильный ответ
        data.extend(px);     // Остальные элементы: пиксели картинки
        datas.push(data);
        }
    }

    Ok(datas)
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut net = NeuralNetwork::new(784, 64, 10);
    let data = read_parquet_file("./train-00000-of-00001.parquet")?;
    println!("Загружено примеров: {}", data.len());

    let limit = 2000;          // для быстрого теста; потом убери .take(limit)
    let epochs = 5;
    let lr = 0.05;

    for epoch in 0..epochs {
        let mut total = 0.0;
        for sample in data.iter().take(limit) {
            total += net.train(sample, lr);
        }
        println!(
            "эпоха {}/{}: средняя ошибка {:.4}",
            epoch + 1, epochs, total / limit as f32
        );
    }

    // точность на тех же примерах
    let mut correct = 0;
    for sample in data.iter().take(limit) {
        let (_, out) = net.feed_forward(&sample[1..]);
        let pred = out.iter().enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i).unwrap();
        if pred == sample[0] as usize { correct += 1; }
    }
    println!("точность: {:.2}%", 100.0 * correct as f32 / limit as f32);

    net.save_weights();

    let (_, output) = net.feed_forward(&data[0][1..]);
    println!("Правильный ответ: {}", data[0][0]);
    show_prediction(&output);
    Ok(())
}