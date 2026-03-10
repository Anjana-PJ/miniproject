// Reset page function
function resetPage() {
    window.location.href = "/";
}


/* Modal Code (for page 2 if used) */

const modal = document.getElementById("infoModal");
const btn = document.getElementById("moreInfoBtn");
const span = document.getElementsByClassName("close")[0];

if(btn){
  btn.onclick = function() {
    modal.style.display = "block";
  }
}

if(span){
  span.onclick = function() {
    modal.style.display = "none";
  }
}

window.onclick = function(event) {
  if (event.target == modal) {
    modal.style.display = "none";
  }
}
