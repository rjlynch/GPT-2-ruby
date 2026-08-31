# ChatGPT
class Lion
  attr_reader :params

  def initialize(
    params,
    lr: 1e-4,
    betas: [0.9, 0.99],
    weight_decay: 0.0
  )
    raise ArgumentError, "lr must be positive" unless lr > 0

    unless betas.all? { |beta| beta.between?(0.0, 1.0) }
      raise ArgumentError, "betas must be between 0 and 1"
    end

    @params = params.to_a
    @lr = lr
    @beta1, @beta2 = betas
    @weight_decay = weight_decay

    @exp_avgs = {}
  end

  def zero_grad
    @params.each do |param|
      next unless param.grad

      param.grad.zero!
    end
  end

  def step
    Torch.no_grad do
      @params.each do |param|
        grad = param.grad
        next unless grad

        exp_avg = (@exp_avgs[param.object_id] ||= Torch.zeros_like(param))

        # Decoupled weight decay
        param.mul!(1.0 - @lr * @weight_decay)

        # Lion update direction:
        #
        # sign(beta1 * exp_avg + (1 - beta1) * grad)
        update =
          exp_avg
            .clone
            .mul!(@beta1)
            .add!(grad, alpha: 1.0 - @beta1)
            .sign

        # Update parameters
        param.add!(update, alpha: -@lr)

        # Update exponential moving average
        exp_avg
          .mul!(@beta2)
          .add!(grad, alpha: 1.0 - @beta2)
      end
    end
  end
end
