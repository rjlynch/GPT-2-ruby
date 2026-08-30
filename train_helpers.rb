module TrainHelpers
  extend self

  def calc_loss_batch(input_batch, target_batch, model, device)
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model.forward(input_batch)
    loss = Torch::NN::Functional.cross_entropy(
      logits.flatten(0, 1), target_batch.flatten
    )

    loss
  end

  def calc_loss_loader(data_loader, model, device, num_batches: nil)
    total_loss = 0

    if data_loader.length == 0
      num_batches = Float::NAN
    elsif num_batches.nil?
      num_batches = data_loader.length
    else
      num_batches = [num_batches, data_loader.length].min
    end

    data_loader.each_with_index do |(input_batch, target_batch), i|
      if i < num_batches
        loss = calc_loss_batch(input_batch, target_batch, model, device)
        total_loss += loss.item
      else
        break
      end
    end

    total_loss.to_f / num_batches.to_f
  end

  def evaluate_model(model:, train_loader:, val_loader:, device:, eval_iter:)
    train_loss = nil
    val_loss = nil

    model.eval

    Torch.no_grad do
      train_loss = calc_loss_loader(
        train_loader,
        model,
        device,
        num_batches: eval_iter
      )

      val_loss = calc_loss_loader(
        val_loader,
        model,
        device,
        num_batches: eval_iter
      )
    end

    model.train

    [train_loss, val_loss]
  end

  def generate_and_print_sample(model:, tokenizer:, device:, start_context:)
    model.eval
    context_size = model.pos_emb.weight.shape[0]
    encoded = TextHelpers.text_to_token_ids(start_context, tokenizer).to(device)

    Torch.no_grad do
      token_ids = TextHelpers.generate_text_simple(
        model: model,
        idx: encoded,
        max_new_tokens: 50,
        context_size: context_size
      )

      decoded_text = TextHelpers.token_ids_to_text(token_ids, tokenizer)

      puts decoded_text.gsub("\n", " ")
    end

    model.train
  end

  def train_model_simple(
    model:,
    train_loader:,
    val_loader:,
    optimizer:,
    device:,
    num_epochs:,
    eval_freq:,
    eval_iter:,
    start_context:,
    tokenizer:
  )
    train_losses = []
    val_losses = []
    track_tokens_seen = []
    tokens_seen = 0
    global_step = -1

    num_epochs.times do |epoch|
      model.train

      train_loader.each do |input_batch, target_batch|
        optimizer.zero_grad

        loss = calc_loss_batch(input_batch, target_batch, model, device)

        unless loss.isfinite.all.item
          raise "Non-finite loss at epoch #{epoch + 1}, step #{global_step + 1}"
        end

        loss.backward

        model.parameters.each_with_index do |parameter, index|
          next unless parameter.grad

          unless parameter.grad.isfinite.all.item
            raise "Non-finite gradient in parameter #{index}"
          end
        end

        optimizer.step
        tokens_seen += input_batch.numel
        global_step += 1

        if global_step % eval_freq == 0
          train_loss, val_loss = evaluate_model(
            model:, train_loader:, val_loader:, device:, eval_iter:
          )
          train_losses << train_loss
          val_losses << val_loss
          track_tokens_seen << tokens_seen

          puts "Ep #{epoch + 1} (Step #{global_step})"
          puts "Train loss #{train_loss.round(3)}"
          puts "Val loss #{val_loss.round(3)}"
        end
      end

      generate_and_print_sample(model:, tokenizer:, device:, start_context:)
    end

    [train_losses, val_losses, track_tokens_seen]
  end

  def custom_collate_fn(
    batch,
    pad_token_id: 50256,
    ignore_index: -100,
    allowed_max_length: nil,
    device: Torch.device("cpu")
  )
    batch_max_length = batch.map(&:length).max + 1

    inputs_lst = []
    targets_lst = []

    batch.each do |item|
      new_item = item + [pad_token_id]

      padded = new_item + [pad_token_id] * (batch_max_length - new_item.length)

      inputs = Torch.tensor(padded[0...-1])
      targets = Torch.tensor(padded[1..])

      mask = Torch.eq(targets, pad_token_id)

      indices = Torch.nonzero(mask).squeeze

      if indices.numel > 1
        targets[indices[1..]] = ignore_index
      end

      if allowed_max_length
        inputs = inputs[0...allowed_max_length]
        targets = targets[0...allowed_max_length]
      end

      inputs_lst << inputs
      targets_lst << targets
    end

    inputs_tensor = Torch.stack(inputs_lst).to(device)
    targets_tensor = Torch.stack(targets_lst).to(device)

    [
      inputs_tensor,
      targets_tensor
    ]
  end
end
