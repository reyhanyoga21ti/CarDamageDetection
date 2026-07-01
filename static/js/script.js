const imageInput = document.getElementById("image");

const filename = document.getElementById("filename");

imageInput.addEventListener("change", function(){

    if(this.files.length > 0){

        filename.innerText = this.files[0].name;

    }

});