use rand::{RngExt};
use std::error::Error;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::Field;
use std::fs::File;
use std::path::Path;

struct NeuralNetwork {
    // weights between layers
    input: usize,
    hidden: usize,
    output: usize,
    in_hid_w: Vec<f32>,
    hid_out_w: Vec<f32>,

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
            in_hid_w: vec![0.0; inp * hid],
            hid_out_w: vec![0.0; hid * out],
            hid_b: vec![0.0; hid],
            out_b: vec![0.0; out],
        };

        Self::fill_array(&mut net.in_hid_w, -0.5, 0.5);
        Self::fill_array(&mut net.hid_out_w, -0.5, 0.5);
        Self::fill_array(&mut net.hid_b, -0.5, 0.5);
        Self::fill_array(&mut net.out_b, -0.5, 0.5);

        net
    }

    fn fill_array(arr: &mut Vec<f32>, min: f32, max: f32) {
        let mut rng = rand::rng(); // Note: use rand::thread_rng() if on rand < 0.9
        for value in arr.iter_mut() {
            *value = rng.random_range(min..max);
        }
    }
    fn feed_forward(&self, input: &[f32]) -> Vec<f32> {
        let mut hidden = vec![0.0; self.hidden];
        for h in 0..self.hidden{
            let mut sum = self.hid_b[h];
            for i in 0..input.len() {
                sum += input[i] * self.in_hid_w[h * self.input + i];
            };
            hidden[h] = sum.max(0.0);
        };

        let mut output = vec![0.0; self.output];
        for o in 0..self.output{
            let mut sum = self.out_b[o];
            for i in 0..self.hidden {
                sum += hidden[i] * self.hid_out_w[o * hidden.len() + i];
            };
            output[o] = sum;
        };
        output
    }
}

// Принимает "сырой" выход feed_forward (логиты),
// превращает его в проценты и показывает выбранную цифру.
fn show_prediction(output: &[f32]) {
    // --- softmax: логиты -> вероятности (сумма = 1) ---
    let max = output.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = output.iter().map(|z| (z - max).exp()).collect();
    let total: f32 = exps.iter().sum();
    let probs: Vec<f32> = exps.iter().map(|e| e / total).collect();

    // --- argmax: какая цифра набрала больше всего процентов ---
    let mut chosen = 0usize;
    let mut best = f32::NEG_INFINITY;
    for (digit, &p) in probs.iter().enumerate() {
        if p > best {
            best = p;
            chosen = digit;
        }
    }

    // --- печать ---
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
    let net = NeuralNetwork::new(784, 64, 10);
    let data = read_parquet_file("./train-00000-of-00001.parquet")?;

    let label = data[0][0];
    let pixels = &data[0][1..];

    println!("Правильный ответ: {}", label);
    let output = net.feed_forward(pixels);
    show_prediction(&output);
    Ok(())
}
