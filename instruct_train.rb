require "debug"
require "tokenizers"
require "torch"
require "safetensors"
require_relative "config"
require_relative "gpt_model"
require_relative "layer_norm"
require_relative "gelu"
require_relative "feed_forward"
require_relative "multi_head_attention"
require_relative "transformer_block"
require_relative "text_helpers"
require_relative "train_helpers"
require_relative "gpt_2_weights"
require_relative "instruction_dataset"
require_relative "instruct_helpers"

num_workers = 0

batch_size = 8

if Torch::CUDA.available?
  device = Torch.device("cuda")
else
  device = Torch.device("cpu")
end

tokenizer = Tokenizers.from_pretrained("gpt2")

Torch.manual_seed(123)

data_dir = ENV.fetch("DATA_DIR", "data")
weights_dir = ENV.fetch("WEIGHTS_DIR", "weights")

data = JSON.parse(File.read(File.join(data_dir, "instructions-data.json")))

train_portion = data.size.to_i * 0.85
test_portion = data.size.to_i * 0.1
# val_portion = data.size.to_i - test_portion - test_portion

train_data = data[0...train_portion]
test_data = data[train_portion...train_portion + test_portion]
val_data = data[train_portion + test_portion..]

customized_collate_fn = -> batch do
  TrainHelpers.custom_collate_fn(
    batch,
    device: device,
    allowed_max_length: 1024
  )
end

train_dataset = InstructionDataset.new(train_data, tokenizer)
train_loader = Torch::Utils::Data::DataLoader.new(
  train_dataset,
  batch_size: batch_size,
  shuffle: true,
  collate_fn: customized_collate_fn
)

val_dataset = InstructionDataset.new(val_data, tokenizer)
val_loader = Torch::Utils::Data::DataLoader.new(
  val_dataset,
  batch_size: batch_size,
  shuffle: false,
  collate_fn: customized_collate_fn
)

test_dataset = InstructionDataset.new(test_data, tokenizer)
test_loader = Torch::Utils::Data::DataLoader.new(
  test_dataset,
  batch_size: batch_size,
  shuffle: false,
  collate_fn: customized_collate_fn
)

weights = GPT2Weights.weights("gpt2-medium-355M.safetensors")
model = GPTModel.new(GPT_2_MEDIUM_355M)
model.load_state_dict(weights)
model.to(device)

start_time = Time.now

Torch.manual_seed(123)

optimizer = Torch::Optim::AdamW.new(
  model.parameters,
  lr: 0.00005,
  weight_decay: 0.1
)

num_epochs = 2

train_losses, val_losses, tokens_seen = TrainHelpers.train_model_simple(
  model: model,
  train_loader: train_loader,
  val_loader: val_loader,
  optimizer: optimizer,
  device: device,
  num_epochs: num_epochs,
  eval_freq: 5,
  eval_iter: 5,
  start_context: InstructHelpers.format_input(val_data[0]),
  tokenizer: tokenizer
)

Torch.save(model.state_dict, File.join(weights_dir, "instruct-tuned.pth"))

end_time = Time.now

execution_time_minutes = (end_time - start_time) / 60
puts "Training completed in #{execution_time_minutes.round(2)} minutes"
puts "Tokens seen #{tokens_seen}"
puts "Training loss: #{train_losses}"
puts "Validation loss: #{val_losses}"
